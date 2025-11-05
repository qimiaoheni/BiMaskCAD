"""
This module provides utility functions for reading and writing OBJ files,
specifically designed for wireframe CAD models and their metadata.
"""

import json
import numpy as np
from pathlib import Path
import pdb


def read_wire_obj(obj_path):
    """
    Read vertices and metadata from .obj file defining a wire body.
    
    This function parses OBJ files containing wireframe CAD models along with
    extrusion transformation metadata used in CAD operations.
    
    Args:
        obj_path (str): Path to the OBJ file to read
        
    Returns:
        tuple: Contains:
            - vertices (numpy.ndarray): Array of vertex coordinates
            - flat_hyperedge: Hyperedge information (currently placeholder)
            - total_in_outs: Input/output information (currently placeholder)
            - meta_info (dict): Extrusion and transformation metadata
    """
    vertex_list = []
    loops = []

    # Initialize metadata variables
    extrude_values = None
    set_op = None
    t_orig = None
    t_x = None
    t_y = None
    t_z = None

    # Read vertices and curves from OBJ file
    with open(obj_path) as obj_file:
        for line in obj_file:
            tokens = line.split()
            if not tokens:
                continue

            line_type = tokens[0]

            # Process vertex data
            if line_type == "v":
                vertex_list.append([float(x) for x in tokens[1:]])

            # Process group information (currently for debugging)
            if line_type == "g":
                pdb.set_trace()

            # Process metadata comments (lines starting with #)
            if line.startswith('#'):
                meta_data = line.strip('# ').strip(' \n').split(' ')
                meta_name = meta_data[0]
                
                if meta_name == 'Extrude':
                    extrude_values = [float(x) for x in meta_data[1:]]
                elif meta_name == 'T_origin':
                    t_orig = [float(x) for x in meta_data[1:]] 
                elif meta_name == 'T_xaxis':
                    t_x = [float(x) for x in meta_data[1:]] 
                elif meta_name == 'T_yaxis':
                    t_y = [float(x) for x in meta_data[1:]] 
                elif meta_name == 'T_zaxis':
                    t_z = [float(x) for x in meta_data[1:]] 
                elif meta_name == 'ExtrudeOperation:':
                    set_op = meta_data[1]

        # Convert vertex list to numpy array
        vertices = np.array(vertex_list)

        # Compile metadata dictionary
        meta_info = {
            'extrude_value': extrude_values,
            'set_op': set_op,
            't_orig': t_orig,
            't_x': t_x,
            't_y': t_y,
            't_z': t_z
        }

        # Placeholder for future implementation
        total_in_outs = []
        flat_hyperedge = None  # Placeholder for hyperedge data
        
    return np.array(vertex_list, dtype=np.float32), flat_hyperedge, total_in_outs, meta_info


def write_wire_obj(vertices, faces, file_path, transpose=True, scale=1.0):
    """
    Write vertices and faces/edges to OBJ file format.
    
    This function exports CAD geometry data to standard OBJ format, supporting
    both 2D and 3D vertices with optional transformations.
    
    Args:
        vertices (numpy.ndarray): Array of vertex coordinates (Nx2 or Nx3)
        faces (list): List of face/edge indices defining connectivity
        file_path (str): Output file path for the OBJ file
        transpose (bool): Whether to permute 3D coordinates (z,x,y -> x,y,z)
        scale (float): Scaling factor to apply to all vertices
        
    Returns:
        None: Writes directly to the specified file path
    """
    vertex_dimension = vertices.shape[1]
    assert vertex_dimension in (2, 3), "Vertices must be 2D or 3D"
    
    # Apply coordinate transformation for 3D vertices if requested
    if transpose and vertex_dimension == 3:
        # Permute 3D vertices: original [z, x, y] -> standard [x, y, z]
        vertices = vertices[:, [1, 2, 0]]
    
    # Apply scaling to all vertices
    vertices *= scale
    
    # Determine face index offset (OBJ files use 1-based indexing)
    if faces is not None and len(faces) > 0:
        if min(min(faces)) == 0:
            f_add = 1  # Add 1 if indices are 0-based
        else:
            f_add = 0  # No addition needed if already 1-based
    
    # Write vertices and faces to OBJ file
    with open(file_path, "w") as f:
        # Write vertex coordinates
        for v in vertices:
            if vertex_dimension == 2:
                f.write("v {} {} {}\n".format(v[0], v[1], 0.0))
            else:
                f.write("v {} {} {}\n".format(v[0], v[1], v[2]))
        
        # Write face/edge connectivity
        if faces is not None:
            for face in faces:
                line = "l"  # 'l' for line elements in OBJ format
                for i in face:
                    # Convert to 1-based indexing for OBJ format
                    line += " {}".format(i + 1)
                line += "\n"
                f.write(line)


# Example usage and testing
if __name__ == "__main__":
    """
    Demonstration of OBJ utility functions.
    
    Example usage:
        # Read a wireframe OBJ file
        vertices, edges, in_outs, meta = read_wire_obj("model.obj")
        
        # Write vertices and faces to new OBJ file
        write_wire_obj(vertices, faces, "output.obj", scale=0.5)
    """
    
    # Create sample 3D vertices (cube corners)
    sample_vertices = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],  # Bottom face
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]   # Top face
    ])
    
    # Define cube edges (wireframe)
    sample_faces = [
        [0, 1], [1, 2], [2, 3], [3, 0],  # Bottom edges
        [4, 5], [5, 6], [6, 7], [7, 4],  # Top edges  
        [0, 4], [1, 5], [2, 6], [3, 7]   # Vertical edges
    ]
    
    # Write sample cube to OBJ file
    write_wire_obj(sample_vertices, sample_faces, "sample_cube.obj")
    
    print("Sample OBJ file created: sample_cube.obj")