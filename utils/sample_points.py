"""
Point Cloud Sampling Utility for CAD Models
This module provides functionality for sampling points from STL mesh files and exporting them as PLY point clouds.
It supports parallel processing for efficient handling of multiple files.
"""

import os
import argparse
import ntpath
from tqdm import tqdm
import multiprocessing
from pathlib import Path
from glob import glob
import trimesh
from trimesh.sample import sample_surface
from plyfile import PlyData, PlyElement
import numpy as np


def write_ply(points, filename, text=False):
    """
    Write point cloud data to a PLY format file.
    
    Args:
        points (np.ndarray): Nx3 array of point coordinates
        filename (str): Output file path
        text (bool): Whether to write in text format (default: False for binary)
    """
    points = [(points[i, 0], points[i, 1], points[i, 2]) for i in range(points.shape[0])]
    vertex = np.array(points, dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4')])
    el = PlyElement.describe(vertex, 'vertex', comments=['vertices'])
    with open(filename, mode='wb') as f:
        PlyData([el], text=text).write(f)


def find_files(folder, extension):
    """
    Find all files with specific extension in a directory.
    
    Args:
        folder (str): Directory path to search
        extension (str): File extension to match (e.g., '.stl')
    
    Returns:
        list: Sorted list of Path objects for matching files
    """
    return sorted([Path(os.path.join(folder, f)) for f in os.listdir(folder) if f.endswith(extension)])


class SamplePoints:
    """
    Main class for point cloud sampling operations.
    Handles command-line arguments and coordinates sampling process.
    """

    def __init__(self):
        """
        Initialize the SamplePoints application by parsing command line arguments.
        """
        parser = self.get_parser()
        self.options = parser.parse_args()

    def get_parser(self):
        """
        Define and configure command line argument parser.
        
        Returns:
            argparse.ArgumentParser: Configured parser object
        """
        parser = argparse.ArgumentParser(description='Sample points from meshes stored as STL files.')
        parser.add_argument('--in_dir', type=str, help='Path to input directory containing STL files.')
        parser.add_argument('--out_dir', type=str, help='Path to output directory for PLY point clouds.')
        return parser

    def run_parallel(self, project_folder):
        """
        Process all STL files in a single project folder to generate point clouds.
        
        Args:
            project_folder (str): Path to the project folder containing STL files
        
        Returns:
            str: project_folder if exception occurs, otherwise None
        """
        out_folder = os.path.join(project_folder, self.options.out_dir)
        if not os.path.exists(out_folder):
            os.makedirs(out_folder)

        files = find_files(project_folder, 'final.stl')
        
        for filepath in files:
            N_POINTS = 2000  # Number of points to sample from each mesh
            try:
                # Load mesh and sample points
                out_mesh = trimesh.load(str(filepath))
                out_pc, _ = sample_surface(out_mesh, N_POINTS)
                
                # Save sampled points as PLY file
                save_path = os.path.join(out_folder, ntpath.basename(filepath)[:-4] + '_pcd.ply')
                write_ply(out_pc, save_path)

            except Exception as ex:
                # Return folder name if exception occurs for debugging
                return project_folder
        return

    def run(self):
        """
        Main execution method that processes all project folders in parallel.
        Uses multiprocessing for efficient processing of multiple directories.
        """
        project_folders = sorted(glob(self.options.in_dir + '/*/'))
        num_cpus = multiprocessing.cpu_count()
        
        # Create multiprocessing pool and process folders in parallel
        with multiprocessing.Pool(num_cpus) as pool:
            convert_iter = pool.imap(self.run_parallel, project_folders)
            for _ in tqdm(convert_iter, total=len(project_folders)):
                pass  # Progress bar updates for each completed folder


if __name__ == '__main__':
    """
    Main entry point for the point cloud sampling application.
    """
    app = SamplePoints()
    app.run()