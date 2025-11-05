"""
CAD Data Conversion Module
"""

import pickle
import argparse
import numpy as np

# Hyperparameters from SkexGen project for coordinate normalization
SKETCH_R = 1
RADIUS_R = 1
EXTRUDE_R = 1.0
SCALE_R = 1.4
OFFSET_R = 0.9
PIX_PAD = 4
CMD_PAD = 3
COORD_PAD = 4
EXT_PAD = 1
EXTRA_PAD = 1
R_PAD = 2


def create_curve_str(se_xy, se_cmd):
    """
    Convert curve data to structured text representation.
    
    Args:
        se_xy (numpy.ndarray): Coordinate data for the curve
        se_cmd (int): Command type (0=line, 1=arc, 2=circle)
    
    Returns:
        tuple: (curve_string, xy_offset) where:
            - curve_string: Structured text representation of the curve
            - xy_offset: Number of coordinate elements consumed by this curve
    
    Raises:
        ValueError: If invalid command type is provided
    """
    curve_str = ""
    xy_offset = 0
    
    if se_cmd == 0:  # line
        curve_str = " line," + ",".join(str(x) for x in se_xy[0])
        xy_offset = 2
    elif se_cmd == 1:  # arc
        curve_str = " arc," + ",".join(str(x) for x in se_xy[0:2].flatten())
        xy_offset = 3
    elif se_cmd == 2:  # circle
        if args.circle_type == 'udlr':
            curve_str = " circle," + ",".join(str(x) for x in se_xy[0:4].flatten())
        elif args.circle_type == 'ldru':
            se_xyx = np.concatenate([se_xy[3], se_xy[1], se_xy[2], se_xy[0]], axis=0)
            curve_str = " circle," + ",".join(str(x) for x in se_xyx)  # counter-clockwise
        elif args.circle_type == 'diam':
            curve_str = " circle," + ",".join(str(x) for x in se_xy[0:4].flatten())  # diameter
        elif args.circle_type == 'or':
            se_xyx = np.concatenate([(se_xy[0] + se_xy[1]) // 2, 
                                   np.array([(se_xy[0, 1] - se_xy[1, 1]) // 2])], axis=0)
            curve_str = " circle," + ",".join(str(x) for x in se_xyx.flatten())  # center & radius
        xy_offset = 5
    
    curve_str += " <curve_end>"
    return curve_str, xy_offset


def create_sketch_str(se_xy, se_cmd):
    """
    Convert sketch data to structured text representation.
    
    Args:
        se_xy (numpy.ndarray): Coordinate data for the sketch
        se_cmd (list): List of commands defining the sketch structure
    
    Returns:
        str: Structured text representation of the entire sketch
    
    Raises:
        ValueError: If invalid command type is encountered or coordinate mismatch occurs
    """
    sketch_str = ""
    len_xy, len_cmd = len(se_xy), len(se_cmd)
    xy_idx = 0
    
    for cmd_item in se_cmd:  # Process each command in sequence
        if 0 <= cmd_item <= 2:  # Curve command (line, arc, circle)
            curve_str, xy_offset = create_curve_str(se_xy[xy_idx:], cmd_item)
            sketch_str += curve_str
            xy_idx += xy_offset
        elif cmd_item == -1:  # Loop end marker
            sketch_str += " <loop_end>"
            xy_idx += 1
        elif cmd_item == -2:  # Face end marker
            sketch_str += " <face_end>"
            xy_idx += 1
        elif cmd_item == -3:  # Sketch end marker
            sketch_str += " <sketch_end>"
            xy_idx += 1
        else:
            raise ValueError("Invalid command: " + str(cmd_item))
    
    # Validate coordinate consumption
    if xy_idx != len_xy:
        raise ValueError("Coordinate index mismatch: xy_idx != len_xy")
    
    return sketch_str


def create_extrude_str(se_ext):
    """
    Convert extrusion data to structured text representation.
    
    Args:
        se_ext (numpy.ndarray): Extrusion parameters array
    
    Returns:
        str: Structured text representation of extrusion operation
    
    Raises:
        ValueError: If invalid extrusion operation type is encountered
    """
    extrude_str = ""
    
    # Determine extrusion operation type
    if se_ext[14] == 1:
        extrude_str += "add"
    elif se_ext[14] == 2:
        extrude_str += "cut"
    elif se_ext[14] == 3:
        extrude_str += "intersect"
    else:
        raise ValueError("Invalid extrude operation: " + str(se_ext[14]))
    
    # Add extrusion parameters with appropriate padding adjustments
    extrude_str += "," + ",".join(str(x - EXT_PAD) for x in se_ext[0:5])  # ext_v, ext_T
    extrude_str += "," + ",".join(str(x - R_PAD) for x in se_ext[5:14])   # ext_R
    extrude_str += "," + ",".join(str(x - EXT_PAD) for x in se_ext[15:18]) # scale, offset
    
    # Add extrusion end marker
    extrude_str += " <extrusion_end>"
    return extrude_str


def convert(in_path, out_path):
    """
    Main conversion function that processes CAD data files.
    
    Args:
        in_path (str): Path to input pickle file containing SkexGen format data
        out_path (str): Path to output pickle file for converted structured text data
    
    Process:
        1. Loads SkexGen format data
        2. Converts each CAD model to structured text representation
        3. Saves converted data to output file
    """
    # Load input data
    with open(in_path, "rb") as f:
        data = pickle.load(f)
    print("Data loaded: " + str(len(data)) + " samples")

    results = []
    
    # Process each CAD model in the dataset
    for item in data:
        se_str = ""
        num_se = item["num_se"]
        
        # Process each sketch-extrusion pair in the model
        for se_idx in range(num_se):
            # Normalize coordinates and commands
            xy, cmd, ext = (
                item["se_xy"][se_idx] - COORD_PAD,
                item["se_cmd"][se_idx] - CMD_PAD,
                item["se_ext"][se_idx],
            )
            
            # Convert sketch and extrusion to text representation
            se_str += " " + create_sketch_str(xy, cmd).strip()
            se_str += " " + create_extrude_str(ext).strip()
        
        results.append(se_str.strip())

    # Save converted data
    with open(out_path, "wb") as f:
        pickle.dump(results, f)
    print("Data converted: " + str(len(results)) + " samples")


if __name__ == "__main__":
    """
    Command-line interface for CAD data conversion.
    
    Usage:
        python convert.py --in_path <input_file> --out_path <output_file> --circle_type <type>
    
    Arguments:
        --in_path: Path to input SkexGen format pickle file
        --out_path: Path to output structured text pickle file  
        --circle_type: Circle representation method (udlr, ldru, diam, or)
    """
    parser = argparse.ArgumentParser(description="Convert SkexGen CAD data to structured text format")
    parser.add_argument("--in_path", type=str, required=True, 
                       help="Path to input pickle file in SkexGen format")
    parser.add_argument("--out_path", type=str, required=True,
                       help="Path to output pickle file for converted data")
    parser.add_argument("--circle_type", type=str, required=True,
                       help="Circle representation type: udlr, ldru, diam, or")
    
    args = parser.parse_args()
    convert(args.in_path, args.out_path)