"""
This module provides helper functions for creating geometric entities,
coordinate transformations, and exporting CAD shapes to STL format.
It uses Open CASCADE Technology (OCC) for core geometric operations.
"""

import os
from OCC.Core.gp import gp_Pnt, gp_Vec, gp_Dir, gp_XYZ, gp_Ax3, gp_Trsf, gp_Pln
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.StlAPI import StlAPI_Writer


def create_xyz(xyz):
    """
    Create a gp_XYZ object from a dictionary containing x, y, z coordinates.
    
    Args:
        xyz (dict): Dictionary with keys 'x', 'y', 'z' representing coordinates
    
    Returns:
        gp_XYZ: OCC XYZ coordinate object
    """
    return gp_XYZ(xyz["x"], xyz["y"], xyz["z"])


def get_ax3(transform_dict):
    """
    Create a gp_Ax3 coordinate system from transformation dictionary.
    
    The coordinate system is defined by origin, x-axis, y-axis, and z-axis vectors.
    
    Args:
        transform_dict (dict): Dictionary containing:
            - origin: dict with x,y,z coordinates
            - x_axis: dict with x,y,z components
            - y_axis: dict with x,y,z components  
            - z_axis: dict with x,y,z components
    
    Returns:
        gp_Ax3: OCC coordinate system object
    """
    origin = create_xyz(transform_dict["origin"])
    x_axis = create_xyz(transform_dict["x_axis"])
    y_axis = create_xyz(transform_dict["y_axis"])
    z_axis = create_xyz(transform_dict["z_axis"])
    # Create new coordinate system (origin, Normal direction, x-axis direction)
    axis3 = gp_Ax3(gp_Pnt(origin), gp_Dir(z_axis), gp_Dir(x_axis))
    return axis3


def get_transform(transform_dict):
    """
    Create an inverse transformation from transformation dictionary.
    
    Args:
        transform_dict (dict): Transformation dictionary as described in get_ax3
    
    Returns:
        gp_Trsf: Inverse transformation object
    """
    axis3 = get_ax3(transform_dict)
    transform_to_local = gp_Trsf()
    transform_to_local.SetTransformation(axis3)
    return transform_to_local.Inverted()


def create_sketch_plane(transform_dict):
    """
    Create a plane for sketching from transformation dictionary.
    
    Args:
        transform_dict (dict): Transformation dictionary as described in get_ax3
    
    Returns:
        gp_Pln: OCC plane object
    """
    axis3 = get_ax3(transform_dict)
    return gp_Pln(axis3)


def create_point(point_dict, transform):
    """
    Create a point from dictionary and apply transformation.
    
    Args:
        point_dict (dict): Dictionary with keys 'x', 'y', 'z' representing point coordinates
        transform (gp_Trsf): Transformation to apply to the point
    
    Returns:
        gp_Pnt: Transformed point object
    """
    pt2d = gp_Pnt(point_dict["x"], point_dict["y"], point_dict["z"])
    return pt2d.Transformed(transform)


def create_unit_vec(vec_dict, transform):
    """
    Create a unit vector from dictionary and apply transformation.
    
    Args:
        vec_dict (dict): Dictionary with keys 'x', 'y', 'z' representing vector components
        transform (gp_Trsf): Transformation to apply to the vector
    
    Returns:
        gp_Dir: Transformed unit vector object
    """
    vec2d = gp_Dir(vec_dict["x"], vec_dict["y"], vec_dict["z"])
    return vec2d.Transformed(transform)


def write_stl_file(a_shape, filename, mode="ascii", linear_deflection=0.001, angular_deflection=0.5):
    """
    Export a CAD shape to an STL file after meshing.
    
    Args:
        a_shape (TopoDS_Shape): The CAD shape to export
        filename (str): Output file path
        mode (str, optional): Export mode, "ascii" or "binary". Defaults to "ascii"
        linear_deflection (float, optional): Mesh accuracy parameter. Lower values yield more accurate meshes. Defaults to 0.001
        angular_deflection (float, optional): Mesh accuracy parameter. Lower values yield more accurate meshes. Defaults to 0.5
    
    Raises:
        AssertionError: If shape is null, mode is invalid, or meshing fails
        IOError: If file is not successfully written to disk
    
    Note:
        The shape must be explicitly meshed before export using BRepMesh_IncrementalMesh
    """
    if a_shape.IsNull():
        raise AssertionError("Shape is null.")
    if mode not in ["ascii", "binary"]:
        raise AssertionError("mode should be either ascii or binary")
    if os.path.isfile(filename):
        print("Warning: %s file already exists and will be replaced" % filename)
    
    # Mesh the shape using incremental meshing algorithm
    mesh = BRepMesh_IncrementalMesh(a_shape, linear_deflection, False, angular_deflection, True)
    mesh.Perform()
    if not mesh.IsDone():
        raise AssertionError("Mesh is not done.")

    # Initialize STL writer and configure output mode
    stl_exporter = StlAPI_Writer()
    if mode == "ascii":
        stl_exporter.SetASCIIMode(True)
    else:  # binary mode
        stl_exporter.SetASCIIMode(False)
    
    # Write the meshed shape to file
    stl_exporter.Write(a_shape, filename)

    # Verify file was created successfully
    if not os.path.isfile(filename):
        raise IOError("File not written to disk.")