"""
This module provides functionality for converting parametric OBJ files to STL and STEP formats,
with support for parallel processing and model validation using OpenCASCADE.
"""

import os
import argparse
from pathlib import Path
from tqdm import tqdm
from multiprocessing import Pool
from glob import glob
from obj_reconverter import OBJReconverter
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from geometry.obj_parser import OBJParser
from utils import write_stl_file
from OCC.Extend.DataExchange import write_step_file
import signal
from contextlib import contextmanager

# Number of threads for parallel processing
NUM_THREADS = 36


@contextmanager
def timeout(time):
    """
    Context manager for implementing timeout functionality.
    
    Args:
        time (int): Timeout duration in seconds
    
    Yields:
        None: Allows code execution within timeout context
    
    Raises:
        Exception: If operation exceeds timeout duration
    """
    # Register a function to raise a TimeoutError on the signal
    signal.signal(signal.SIGALRM, raise_timeout)
    # Schedule the signal to be sent after specified time
    signal.alarm(time)
    
    try:
        yield
    except TimeoutError:
        raise Exception("time out")
    finally:
        # Unregister the signal to prevent accidental triggering
        signal.signal(signal.SIGALRM, signal.SIG_IGN)


def raise_timeout(signum, frame):
    """
    Signal handler for raising TimeoutError.
    
    Args:
        signum: Signal number
        frame: Current stack frame
    
    Raises:
        TimeoutError: Always raised when signal is received
    """
    raise TimeoutError


def find_files(folder, extension):
    """
    Find all files with specified extension in given folder.
    
    Args:
        folder (str): Directory path to search
        extension (str): File extension to match (e.g., '.obj')
    
    Returns:
        list: Sorted list of Path objects for matching files
    """
    return sorted([
        Path(os.path.join(folder, f)) 
        for f in os.listdir(folder) 
        if f.endswith(extension)
    ])


def run_parallel(project_folder):
    """
    Process a single project folder containing parametric OBJ files.
    
    Args:
        project_folder (str): Path to folder containing CAD files
    
    Returns:
        TopoDS_Shape: Resulting CAD solid or None if processing failed
    """
    output_folder = project_folder
    param_objs = find_files(project_folder, 'param.obj')

    cur_solid = None
    extrude_idx = 0
    
    # Process each parametric OBJ file in sequence
    for obj in param_objs:
        try:
            with timeout(30):
                # Parse OBJ file and extract geometry information
                parser = OBJParser(obj)
                _, faces, meta_info = parser.parse_file(1.0)
                
                # Convert OBJ data to CAD solid
                converter = OBJReconverter()
                ext_solid, _, _ = converter.parse_obj(faces, meta_info)
                
                # Apply Boolean operations based on set operation type
                set_op = meta_info["set_op"]
                if set_op == "NewBodyFeatureOperation" or set_op == "JoinFeatureOperation":
                    if cur_solid is None:
                        cur_solid = ext_solid
                    else:
                        cur_solid = converter.my_op(cur_solid, ext_solid, 'fuse')
                elif set_op == "CutFeatureOperation":
                    cur_solid = converter.my_op(cur_solid, ext_solid, 'cut')
                elif set_op == "IntersectFeatureOperation":
                    cur_solid = converter.my_op(cur_solid, ext_solid, 'common')
                else:
                    raise Exception("Unknown operation type")

                # Validate the resulting solid
                analyzer = BRepCheck_Analyzer(cur_solid)
                if not analyzer.IsValid():
                    raise Exception("brep check failed")
                
                extrude_idx += 1
                
        except Exception as ex:
            # Return None if any processing step fails
            msg = [project_folder, str(ex)[:100]]
            return None

    # Export final solid to STL and STEP formats
    try:
        with timeout(30):
            # Generate STL file
            stl_name = Path(output_folder).stem + '_' + str(extrude_idx).zfill(3) + "_final.stl"
            output_path = os.path.join(output_folder, stl_name)
            write_stl_file(cur_solid, output_path, linear_deflection=0.001, angular_deflection=0.5)

            # Generate STEP file
            step_name = Path(output_folder).stem + '_' + str(extrude_idx).zfill(3) + "_final.step"
            output_path = os.path.join(output_folder, step_name)
            write_step_file(cur_solid, output_path)

    except Exception as ex:
        msg = [project_folder, str(ex)[:500]]
        return None

    return cur_solid


if __name__ == "__main__":
    """
    Main entry point for CAD model conversion script.
    
    Processes multiple CAD folders in parallel using multiprocessing.
    """
    parser = argparse.ArgumentParser(description="CAD Model Conversion Tool")
    parser.add_argument(
        "--data_folder", 
        type=str, 
        required=True,
        help="Path to directory containing CAD folders to process"
    )
    args = parser.parse_args()
    
    print(f"Processing directory: {args.data_folder}")
    
    # Find all subdirectories containing CAD data
    cad_folders = sorted(glob(args.data_folder + '/*/'))
    print(f"Found {len(cad_folders)} CAD folders to process")
    
    # Process folders in parallel using multiprocessing
    convert_iter = Pool(NUM_THREADS).imap(run_parallel, cad_folders)
    
    # Monitor progress with tqdm progress bar
    for solid in tqdm(convert_iter, total=len(cad_folders)):
        pass  # Results are handled within run_parallel function