"""
This module handles parsing and writing of OBJ files containing CAD sketch data.
It provides functionality to convert between OBJ format and internal CAD representations.
"""

import os
import sys
import numpy as np
from geometry.arc import Arc
from geometry.circle import Circle
from geometry.line import Line
from geometry import geom_utils
import pdb


class OBJParser:
    """
    A class to read and write OBJ files containing CAD sketch data.
    
    This parser handles the conversion between OBJ file format and internal CAD
    representations including vertices, curves, faces, and extrusion metadata.
    """
    
    def __init__(self, pathname=None):
        """
        Initialize the OBJ parser.
        
        Args:
            pathname (str, optional): Path to the OBJ file to parse. Defaults to None.
        """
        self.pathname = pathname

    def convert_vertices(self, vertices):
        """
        Convert vertex coordinates to OBJ format string.
        
        Args:
            vertices (list): List of vertex coordinates as [x, y] or [x, y, z] arrays
            
        Returns:
            str: OBJ formatted vertex strings
        """
        vertex_strings = ""
        for pt in vertices:
            # Format: v 0.123 0.234 0.345 1.0
            vertex_string = f"v {pt[0]} {pt[1]}\n"
            vertex_strings += vertex_string
        return vertex_strings

    def convert_curves(self, faces):
        """
        Convert curve data to OBJ format string.
        
        Args:
            faces (list): List of faces containing loops and curves
            
        Returns:
            tuple: (curve_strings, total_curve_count)
        """
        curve_strings = ""
        total_curve = 0

        # Process each face group
        for group_idx, loops in enumerate(faces):
            curve_strings += f"\nface\n"
            
            # Process each loop (inner and outer)
            for loop in loops: 
                if loop[0].is_outer:  
                    curve_strings += f"out\n"
                else:
                    curve_strings += f"in\n"
                    
                # Process each curve in the loop
                for curve in loop:
                    total_curve += 1
                    if curve.type == 'line':
                        curve_strings += f"l {curve.start_idx} {curve.end_idx}\n"
                    elif curve.type == 'circle':
                        curve_strings += f"c {curve.center_idx} {curve.radius_idx}\n"
                    elif curve.type == 'arc':
                        curve_strings += f"a {curve.start_idx} {curve.mid_idx} {curve.center_idx} {curve.end_idx}\n"

        return curve_strings, total_curve

    def parse3d(self, point3d):
        """
        Parse 3D point coordinates to string format.
        
        Args:
            point3d (list): 3D point coordinates [x, y, z]
            
        Returns:
            str: Space-separated coordinate string
        """
        x = point3d[0]
        y = point3d[1]
        z = point3d[2]
        return f"{x} {y} {z}"

    def write_obj2(self, file, vertices, faces, meta_info, scale=None):
        """
        Write CAD data to OBJ file format (version 2).
        
        Args:
            file (str): Output file path
            vertices (list): List of vertex coordinates
            faces (list): List of faces containing geometric data
            meta_info (dict): Metadata including extrusion and transformation parameters
            scale (float, optional): Scaling factor. Defaults to None.
        """
        vertex_strings = self.convert_vertices(vertices)
        curve_strings, total_curve = self.convert_curves(faces)
        
        with open(file, "w") as fh:
            # Write header metadata
            fh.write("# WaveFront *.obj file\n")
            fh.write(f"# Vertices: {len(vertices)}\n")
            fh.write(f"# Curves: {total_curve}\n")
            fh.write("\n")

            # Write geometric data
            fh.write(vertex_strings)
            fh.write("\n")
            fh.write(curve_strings)
            fh.write("\n")

            # Write extrusion operation
            fh.write("ExtrudeOperation: " + meta_info['set_op'] + "\n")
            extrude_string = 'Extrude '
            for value in meta_info['extrude_value']:
                extrude_string += str(value) + ' '
            fh.write(extrude_string)
            fh.write("\n")
        
            # Write reference plane transformation
            p_orig = self.parse3d(meta_info['t_orig'])
            x_axis = self.parse3d(meta_info['t_x'])
            y_axis = self.parse3d(meta_info['t_y'])
            z_axis = self.parse3d(meta_info['t_z'])
            
            fh.write('T_origin ' + p_orig)
            fh.write("\n")
            fh.write('T_xaxis ' + x_axis)
            fh.write("\n")
            fh.write('T_yaxis ' + y_axis)
            fh.write("\n")
            fh.write('T_zaxis ' + z_axis)
            fh.write("\n")

            # Write scale if provided
            if scale is not None:
                fh.write('Scale ' + str(scale))

    def write_obj(self, file, curve_strings, total_curve, vertex_strings, total_v, meta_info, scale=None):
        """
        Write pre-formatted CAD data to OBJ file.
        
        Args:
            file (str): Output file path
            curve_strings (str): Pre-formatted curve data strings
            total_curve (int): Total number of curves
            vertex_strings (str): Pre-formatted vertex data strings
            total_v (int): Total number of vertices
            meta_info (dict): Metadata including extrusion and transformation parameters
            scale (float, optional): Scaling factor. Defaults to None.
        """
        with open(file, "w") as fh:
            # Write header metadata
            fh.write("# WaveFront *.obj file\n")
            fh.write(f"# Vertices: {total_v}\n")
            fh.write(f"# Curves: {total_curve}\n")
            fh.write("\n")

            # Write geometric data
            fh.write(vertex_strings)
            fh.write("\n")
            fh.write(curve_strings)
            fh.write("\n")

            # Write extrusion operation
            fh.write("ExtrudeOperation: " + meta_info['set_op'] + "\n")
            extrude_string = 'Extrude '
            for value in meta_info['extrude_value']:
                extrude_string += str(value) + ' '
            fh.write(extrude_string)
            fh.write("\n")
        
            # Write reference plane transformation
            p_orig = self.parse3d(meta_info['t_orig'])
            x_axis = self.parse3d(meta_info['t_x'])
            y_axis = self.parse3d(meta_info['t_y'])
            z_axis = self.parse3d(meta_info['t_z'])
            
            fh.write('T_origin ' + p_orig)
            fh.write("\n")
            fh.write('T_xaxis ' + x_axis)
            fh.write("\n")
            fh.write('T_yaxis ' + y_axis)
            fh.write("\n")
            fh.write('T_zaxis ' + z_axis)
            fh.write("\n")

            # Write scale if provided
            if scale is not None:
                fh.write('Scale ' + str(scale))

    def parse_file(self, scale=1.0):
        """
        Parse OBJ file and extract CAD geometric data.
        
        Args:
            scale (float, optional): Scaling factor for coordinates. Defaults to 1.0.
            
        Returns:
            tuple: (vertices, faces, meta_info)
                - vertices (numpy.ndarray): Array of vertex coordinates
                - faces (list): List of faces containing geometric data
                - meta_info (dict): Metadata including extrusion parameters
                
        Raises:
            AssertionError: If file path is invalid or file doesn't exist
        """
        # Validate file path
        assert self.pathname is not None, "File path is None"
        assert self.pathname.exists(), f"No such file: {self.pathname}"

        # Parse vertices
        vertex_list = []
        with open(self.pathname) as obj_file:
            for line in obj_file:
                tokens = line.split()
                if not tokens:
                    continue
                line_type = tokens[0]
                
                # Extract vertex coordinates
                if line_type == "v":
                    vertex_list.append([float(x) for x in tokens[1:]])
                    
        # Scale vertices
        vertices = np.array(vertex_list, dtype=np.float64) * scale

        # Read all lines for processing
        lines = []
        with open(self.pathname) as obj_file:
            for line in obj_file:
                lines.append(line)

        # Parse faces and metadata
        faces = []
        extrude_values = None
        t_orig = None
        t_x = None
        t_y = None
        t_z = None
        set_op = None

        for str_idx, line in enumerate(lines):
            tokens = line.split()
            if not tokens:
                continue
            line_type = tokens[0]

            # Parse face data
            if line_type == "face":
                faces.append(self.read_face(lines, str_idx + 1, vertices))

            # Parse metadata
            meta_data = line.strip('# ').strip(' \n').split(' ')
            meta_name = meta_data[0]
        
            if meta_name == 'Extrude':
                extrude_values = [float(x) for x in meta_data[1:]]
                extrude_values = [x * scale for x in extrude_values]
            elif meta_name == 'T_origin':
                t_orig = [float(x) for x in meta_data[1:]] 
                t_orig = [x * scale for x in t_orig] 
            elif meta_name == 'T_xaxis':
                t_x = [float(x) for x in meta_data[1:]] 
            elif meta_name == 'T_yaxis':
                t_y = [float(x) for x in meta_data[1:]] 
            elif meta_name == 'T_zaxis':
                t_z = [float(x) for x in meta_data[1:]] 
            elif meta_name == 'ExtrudeOperation:':
                set_op = meta_data[1]

        # Package metadata
        meta_info = {
            'extrude_value': extrude_values,
            'set_op': set_op,
            't_orig': t_orig,
            't_x': t_x,
            't_y': t_y,
            't_z': t_z,
        }

        return vertices, faces, meta_info

    def read_face(self, lines, str_idx, vertices):
        """
        Parse face data from OBJ file lines.
        
        Args:
            lines (list): All lines from the OBJ file
            str_idx (int): Starting index for face parsing
            vertices (numpy.ndarray): Array of vertex coordinates
            
        Returns:
            list: List of loops containing geometric curves
        """
        loops = []
        loop = []
        is_outer = True  # Default to outer loop
        
        for line in lines[str_idx:]:
            tokens = line.split()
            if not tokens:
                continue
            line_type = tokens[0]

            # Stop at next face definition
            if line_type == 'face':
                break

            # Start of a new loop
            if line_type == "out" or line_type == "in":
                if len(loop) > 0:
                    loops.append(loop)
                loop = []
                is_outer = (line_type == 'out')

            # Parse line segment
            if line_type == 'l':
                c_tok = tokens[1:]
                curve = Line([int(c_tok[0]), int(c_tok[1])], vertices, is_outer=is_outer)
                loop.append(curve)

            # Parse arc segment
            if line_type == 'a':
                c_tok = tokens[1:]
                curve = Arc([int(c_tok[0]), int(c_tok[1]), int(c_tok[2]), int(c_tok[3])], 
                           vertices, is_outer=is_outer)
                loop.append(curve)

            # Parse circle segment
            if line_type == 'c':
                c_tok = tokens[1:]
                curve = Circle([int(c_tok[0]), int(c_tok[1])], vertices, is_outer=is_outer)
                loop.append(curve)

        # Add the last loop
        if len(loop) > 0:
            loops.append(loop)
            
        return loops