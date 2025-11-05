"""
This module provides comprehensive evaluation metrics for CAD model generation quality,
including Chamfer Distance, Coverage, Minimum Matching Distance, and Jensen-Shannon Divergence.
"""

import torch
import argparse
import os
import numpy as np
from tqdm import tqdm
import random
import warnings
from glob import glob
from scipy.stats import entropy
from sklearn.neighbors import NearestNeighbors
from plyfile import PlyData
from pathlib import Path
from multiprocessing import Pool
from chamfer_distance import ChamferDistance

# Global constants
N_POINTS = 2000
NUM_THREADS = 36


def find_files(folder, extension):
    """
    Find all files with specific extension in a folder.
    
    Args:
        folder (str): Directory path to search
        extension (str): File extension to filter by
    
    Returns:
        list: Sorted list of Path objects for matching files
    """
    return sorted([Path(os.path.join(folder, f)) for f in os.listdir(folder) if f.endswith(extension)])


def read_ply(path):
    """
    Read point cloud data from PLY file.
    
    Args:
        path (str): Path to PLY file
    
    Returns:
        numpy.ndarray: Point cloud data as Nx3 array
    """
    with open(path, 'rb') as f:
        plydata = PlyData.read(f)
        x = np.array(plydata['vertex']['x'])
        y = np.array(plydata['vertex']['y'])
        z = np.array(plydata['vertex']['z'])
        vertex = np.stack([x, y, z], axis=1)
    return vertex


def distChamfer(a, b):
    """
    Compute Chamfer distance between two point clouds.
    
    Args:
        a (torch.Tensor): First point cloud batch
        b (torch.Tensor): Second point cloud batch
    
    Returns:
        tuple: Distance matrices for both directions
    """
    x, y = a, b
    bs, num_points, points_dim = x.size()
    xx = torch.bmm(x, x.transpose(2, 1))
    yy = torch.bmm(y, y.transpose(2, 1))
    zz = torch.bmm(x, y.transpose(2, 1))
    diag_ind = torch.arange(0, num_points).to(a).long()
    rx = xx[:, diag_ind, diag_ind].unsqueeze(1).expand_as(xx)
    ry = yy[:, diag_ind, diag_ind].unsqueeze(1).expand_as(yy)
    P = (rx.transpose(2, 1) + ry - 2 * zz)
    return P.min(1)[0], P.min(2)[0]


def _pairwise_CD(sample_pcs, ref_pcs, batch_size):
    """
    Compute pairwise Chamfer Distance between sample and reference point clouds.
    
    Args:
        sample_pcs (torch.Tensor): Generated point clouds
        ref_pcs (torch.Tensor): Reference point clouds
        batch_size (int): Batch size for computation
    
    Returns:
        torch.Tensor: Distance matrix between all sample-reference pairs
    """
    N_sample = sample_pcs.shape[0]
    N_ref = ref_pcs.shape[0]
    all_cd = []
    matched_gt = []
    pbar = tqdm(range(N_sample))
    chamfer_dist = ChamferDistance()

    for sample_b_start in pbar:
        sample_batch = sample_pcs[sample_b_start]

        cd_lst = []
        for ref_b_start in range(0, N_ref, batch_size):
            ref_b_end = min(N_ref, ref_b_start + batch_size)
            ref_batch = ref_pcs[ref_b_start:ref_b_end]

            batch_size_ref = ref_batch.size(0)
            sample_batch_exp = sample_batch.view(1, -1, 3).expand(batch_size_ref, -1, -1)
            sample_batch_exp = sample_batch_exp.contiguous()

            dl, dr, idx1, idx2 = chamfer_dist(sample_batch_exp, ref_batch)
            cd_lst.append((dl.mean(dim=1) + dr.mean(dim=1)).view(1, -1))

        cd_lst = torch.cat(cd_lst, dim=1)
        all_cd.append(cd_lst)

        hit = np.argmin(cd_lst.detach().cpu().numpy()[0])
        matched_gt.append(hit)
        pbar.set_postfix({"cov": len(np.unique(matched_gt)) * 1.0 / N_ref})

    all_cd = torch.cat(all_cd, dim=0)  # N_sample, N_ref
    return all_cd


def compute_cov_mmd(sample_pcs, ref_pcs, batch_size):
    """
    Compute Coverage (COV) and Minimum Matching Distance (MMD) metrics.
    
    Args:
        sample_pcs (torch.Tensor): Generated point clouds
        ref_pcs (torch.Tensor): Reference point clouds
        batch_size (int): Batch size for computation
    
    Returns:
        dict: Dictionary containing MMD-CD and COV-CD scores
    """
    all_dist = _pairwise_CD(sample_pcs, ref_pcs, batch_size)
    N_sample, N_ref = all_dist.size(0), all_dist.size(1)
    
    min_val_fromsmp, min_idx = torch.min(all_dist, dim=1)
    min_val, _ = torch.min(all_dist, dim=0)
    
    mmd = min_val.mean()
    cov = float(min_idx.unique().view(-1).size(0)) / float(N_ref)
    cov = torch.tensor(cov).to(all_dist)

    return {
        'MMD-CD': mmd.item(),
        'COV-CD': cov.item(),
    }


def jsd_between_point_cloud_sets(sample_pcs, ref_pcs, in_unit_sphere, resolution=28):
    """
    Compute Jensen-Shannon Divergence between two sets of point clouds.
    
    Args:
        sample_pcs (numpy.ndarray): Generated point clouds (S1xR2x3)
        ref_pcs (numpy.ndarray): Reference point clouds (S2xR2x3)
        in_unit_sphere (bool): Whether point clouds are normalized to unit sphere
        resolution (int): Grid resolution for occupancy grid computation
    
    Returns:
        float: JSD value between the two distributions
    """
    sample_grid_var = entropy_of_occupancy_grid(sample_pcs, resolution, in_unit_sphere)[1]
    ref_grid_var = entropy_of_occupancy_grid(ref_pcs, resolution, in_unit_sphere)[1]
    return jensen_shannon_divergence(sample_grid_var, ref_grid_var)


def entropy_of_occupancy_grid(pclouds, grid_resolution, in_sphere=False):
    """
    Estimate entropy of occupancy grid activation patterns for point clouds.
    
    Args:
        pclouds (numpy.ndarray): Point clouds array
        grid_resolution (int): Size of occupancy grid
        in_sphere (bool): Whether to clip to unit sphere
    
    Returns:
        tuple: (entropy value, grid counters)
    """
    epsilon = 10e-4
    bound = 1 + epsilon
    
    # Validate point cloud bounds
    if abs(np.max(pclouds)) > bound or abs(np.min(pclouds)) > bound:
        warnings.warn('Point-clouds are not in unit cube.')
    if in_sphere and np.max(np.sqrt(np.sum(pclouds ** 2, axis=2))) > bound:
        warnings.warn('Point-clouds are not in unit sphere.')

    # Generate grid coordinates
    grid_coordinates, _ = unit_cube_grid_point_cloud(grid_resolution, in_sphere)
    grid_coordinates = grid_coordinates.reshape(-1, 3)
    grid_counters = np.zeros(len(grid_coordinates))
    grid_bernoulli_rvars = np.zeros(len(grid_coordinates))
    
    # Find nearest neighbors for each point
    nn = NearestNeighbors(n_neighbors=1).fit(grid_coordinates)

    for pc in pclouds:
        _, indices = nn.kneighbors(pc)
        indices = np.squeeze(indices)
        
        # Count grid cell activations
        for i in indices:
            grid_counters[i] += 1
        
        indices = np.unique(indices)
        for i in indices:
            grid_bernoulli_rvars[i] += 1

    # Compute entropy
    acc_entropy = 0.0
    n = float(len(pclouds))
    for g in grid_bernoulli_rvars:
        p = 0.0
        if g > 0:
            p = float(g) / n
            acc_entropy += entropy([p, 1.0 - p])

    return acc_entropy / len(grid_counters), grid_counters


def unit_cube_grid_point_cloud(resolution, clip_sphere=False):
    """
    Generate center coordinates for 3D grid cells in unit cube.
    
    Args:
        resolution (int): Grid resolution
        clip_sphere (bool): Whether to clip corners outside unit sphere
    
    Returns:
        tuple: (grid coordinates, spacing)
    """
    grid = np.ndarray((resolution, resolution, resolution, 3), np.float32)
    spacing = 1.0 / float(resolution - 1) * 2
    
    # Create 3D grid
    for i in range(resolution):
        for j in range(resolution):
            for k in range(resolution):
                grid[i, j, k, 0] = i * spacing - 0.5 * 2
                grid[i, j, k, 1] = j * spacing - 0.5 * 2
                grid[i, j, k, 2] = k * spacing - 0.5 * 2

    if clip_sphere:
        grid = grid.reshape(-1, 3)
        grid = grid[np.linalg.norm(grid, axis=1) <= 0.5]

    return grid, spacing


def jensen_shannon_divergence(P, Q):
    """
    Compute Jensen-Shannon Divergence between two distributions.
    
    Args:
        P (numpy.ndarray): First distribution
        Q (numpy.ndarray): Second distribution
    
    Returns:
        float: JSD value
    """
    if np.any(P < 0) or np.any(Q < 0):
        raise ValueError('Negative values.')
    if len(P) != len(Q):
        raise ValueError('Non equal size.')

    # Normalize distributions
    P_ = P / np.sum(P)
    Q_ = Q / np.sum(Q)

    # Compute JSD
    e1 = entropy(P_, base=2)
    e2 = entropy(Q_, base=2)
    e_sum = entropy((P_ + Q_) / 2.0, base=2)
    res = e_sum - ((e1 + e2) / 2.0)

    # Validate with alternative computation
    res2 = _jsdiv(P_, Q_)
    if not np.allclose(res, res2, atol=10e-5, rtol=0):
        warnings.warn('Numerical values of two JSD methods don\'t agree.')

    return res


def _jsdiv(P, Q):
    """
    Alternative implementation of JSD using KL divergence.
    
    Args:
        P (numpy.ndarray): First distribution
        Q (numpy.ndarray): Second distribution
    
    Returns:
        float: JSD value
    """
    def _kldiv(A, B):
        """Compute KL divergence between two distributions."""
        a = A.copy()
        b = B.copy()
        idx = np.logical_and(a > 0, b > 0)
        a = a[idx]
        b = b[idx]
        return np.sum([v for v in a * np.log2(a / b)])

    P_ = P / np.sum(P)
    Q_ = Q / np.sum(Q)
    M = 0.5 * (P_ + Q_)

    return 0.5 * (_kldiv(P_, M) + _kldiv(Q_, M))


def downsample_pc(points, n):
    """
    Downsample point cloud to fixed number of points.
    
    Args:
        points (numpy.ndarray): Input point cloud
        n (int): Target number of points
    
    Returns:
        numpy.ndarray: Downsampled point cloud
    """
    sample_idx = random.sample(list(range(points.shape[0])), n)
    return points[sample_idx]


def normalize_pc(points):
    """
    Normalize point cloud to unit scale.
    
    Args:
        points (numpy.ndarray): Input point cloud
    
    Returns:
        numpy.ndarray: Normalized point cloud
    """
    scale = np.max(np.abs(points))
    points = points / scale
    return points


def collect_pc(cad_folder):
    """
    Collect and preprocess point cloud from CAD folder.
    
    Args:
        cad_folder (str): Path to CAD folder containing point cloud data
    
    Returns:
        numpy.ndarray: Preprocessed point cloud
    """
    pc_path = find_files(os.path.join(cad_folder, 'pcd'), 'final_pcd.ply')
    if len(pc_path) == 0:
        return []
    
    pc_path = pc_path[-1]  # Use final pcd
    pc = read_ply(pc_path)
    
    if pc.shape[0] > N_POINTS:
        pc = downsample_pc(pc, N_POINTS)
    
    pc = normalize_pc(pc)
    return pc


def collect_pc2(cad_folder):
    """
    Alternative point cloud collection function for direct PLY files.
    
    Args:
        cad_folder (str): Path to PLY file
    
    Returns:
        numpy.ndarray: Preprocessed point cloud
    """
    pc = read_ply(cad_folder)
    
    if pc.shape[0] > N_POINTS:
        pc = downsample_pc(pc, N_POINTS)
    
    pc = normalize_pc(pc)
    return pc


def main():
    """
    Main evaluation function for CAD model generation quality assessment.
    
    Computes multiple metrics including COV, MMD, and JSD between generated and reference CAD models.
    """
    parser = argparse.ArgumentParser(description="CAD Evaluation Metrics")
    parser.add_argument("--fake", type=str, required=True, help="Path to generated CAD models")
    parser.add_argument("--real", type=str, required=True, help="Path to reference CAD models")
    parser.add_argument("--output", type=str, help="Output file path for results")
    parser.add_argument("--n_test", type=int, default=3000, help="Number of test samples")
    parser.add_argument("--multi", type=int, default=4, help="Multiplier for sample size")
    parser.add_argument("--times", type=int, default=3, help="Number of evaluation iterations")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for computation")
    parser.add_argument("--n_sample", type=int, default=3000, help="Number of samples to evaluate")
    
    args = parser.parse_args()

    print(f"n_test: {args.n_test}, multiplier: {args.multi}, repeat times: {args.times}")
    
    if args.output is None:
        args.output = args.fake + '_cad_results.txt'

    # Load reference point clouds
    print("Loading reference point clouds...")
    ref_pcs = []
    project_folders = sorted(glob(args.real + '/*/'))
    
    with Pool(NUM_THREADS) as pool:
        load_iter = pool.imap(collect_pc, project_folders)
        for pc in tqdm(load_iter, total=len(project_folders)):
            if len(pc) > 0:
                ref_pcs.append(pc)
    
    ref_pcs = np.stack(ref_pcs, axis=0)
    print(f"Real point clouds: {ref_pcs.shape}")

    # Load generated point clouds
    print("Loading generated point clouds...")
    sample_pcs = []
    project_folders = sorted(glob(args.fake + '/*/'))[:100000]
    
    with Pool(NUM_THREADS) as pool:
        load_iter = pool.imap(collect_pc, project_folders)
        for pc in tqdm(load_iter, total=len(project_folders)):
            if len(pc) > 0:
                sample_pcs.append(pc)
    
    sample_pcs = np.stack(sample_pcs, axis=0)
    print(f"Generated point clouds: {sample_pcs.shape}")

    # Perform multiple evaluation iterations
    print("Starting evaluation...")
    with open(args.output, "w") as fp:
        result_list = []
        
        for i in range(args.times):
            print(f"Iteration {i}...")
            
            # Randomly sample point clouds for evaluation
            select_idx = random.sample(list(range(len(sample_pcs))), args.n_sample)
            rand_sample_pcs = sample_pcs[select_idx]

            select_idx = random.sample(list(range(len(ref_pcs))), args.n_test)
            rand_ref_pcs = ref_pcs[select_idx]

            # Compute JSD
            jsd = jsd_between_point_cloud_sets(rand_sample_pcs, rand_ref_pcs, in_unit_sphere=False)
            
            # Compute COV and MMD on GPU
            with torch.no_grad():
                rand_sample_pcs_tensor = torch.tensor(rand_sample_pcs).cuda()
                rand_ref_pcs_tensor = torch.tensor(rand_ref_pcs).cuda()
                result = compute_cov_mmd(rand_sample_pcs_tensor, rand_ref_pcs_tensor, 
                                        batch_size=args.batch_size)
            
            result.update({"JSD": jsd})
            print(result)
            print(result, file=fp)
            result_list.append(result)

        # Compute average results
        avg_result = {}
        for k in result_list[0].keys():
            avg_result.update({"avg-" + k: np.mean([x[k] for x in result_list])})
        
        result_list.append(avg_result)
        
        print("Average result:")
        print(avg_result)
        print(avg_result, file=fp)

        # Save detailed results to JSON
        import json
        file_path = str(args.n_sample) + 'hy.json'
        with open(file_path, 'w') as file:
            json.dump(result_list, file, indent=4)


if __name__ == '__main__':
    main()