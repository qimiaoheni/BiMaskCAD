"""
This module provides geometric calculation utilities for CAD processing,
including angle calculations, vertex quantization, and coordinate transformations.
"""

import math
import numpy as np


def angle_from_vector_to_x(vec):
    """
    Calculate the angle between a 2D vector and the positive x-axis.
    
    Args:
        vec (numpy.ndarray): 2D vector [x, y]
    
    Returns:
        float: Angle in radians, ranging from 0 to 2π
    
    Raises:
        AssertionError: If input vector is not 2-dimensional
    
    Example:
        >>> angle_from_vector_to_x(np.array([1, 1]))
        0.7853981633974483  # π/4 radians (45 degrees)
    """
    assert vec.size == 2, "Input vector must be 2-dimensional"
    
    # Calculate unit vector
    l = np.linalg.norm(vec)
    uvec = vec / l

    # Determine quadrant and calculate angle
    # Quadrant reference:
    #   2 | 1
    #   -------
    #   3 | 4
    if uvec[0] >= 0:
        if uvec[1] >= 0:
            # Quadrant 1
            angle = math.asin(uvec[1])
        else:
            # Quadrant 4
            angle = 2.0 * math.pi - math.asin(-uvec[1])
    else:
        if vec[1] >= 0:
            # Quadrant 2
            angle = math.pi - math.asin(uvec[1])
        else:
            # Quadrant 3
            angle = math.pi + math.asin(-uvec[1])
    
    return angle


def convert_angle_to_1to360_range(angle_rad):
    """
    Convert angle from radians to degrees in the range 1-360 degrees.
    
    Args:
        angle_rad (float): Angle in radians
    
    Returns:
        float: Angle in degrees, normalized to range [1, 360]
    
    Note:
        Based on Stack Overflow solution for angle range conversion
    
    Example:
        >>> convert_angle_to_1to360_range(-math.pi/4)
        315.0
    """
    angle_deg = math.degrees(angle_rad)
    # Convert angle to range -360 to +360 degrees
    angle_normalized = (int(angle_deg) % 360) + (angle_deg - math.trunc(angle_deg))
    
    # Ensure positive angle in range [1, 360]
    if angle_normalized > 0.0:
        return angle_normalized
    else:
        return angle_normalized + 360.0


def angle_is_between(angle_rad, a_rad, b_rad):
    """
    Check if an angle lies between two other angles (considering circular nature).
    
    Args:
        angle_rad (float): Angle to check (radians)
        a_rad (float): First boundary angle (radians)
        b_rad (float): Second boundary angle (radians)
    
    Returns:
        bool: True if angle is between a and b (considering circular wrap-around)
    
    Example:
        >>> angle_is_between(math.pi, 0, 2*math.pi)  # Is π between 0 and 2π?
        True
    """
    angle_deg = convert_angle_to_1to360_range(angle_rad)
    a_deg = convert_angle_to_1to360_range(a_rad)
    b_deg = convert_angle_to_1to360_range(b_rad)
    
    # Handle circular range checking
    if a_deg < b_deg:
        return a_deg <= angle_deg and angle_deg <= b_deg
    else:
        # Handle wrap-around case (e.g., 350° to 10°)
        return a_deg <= angle_deg or angle_deg <= b_deg


def quantize_verts(verts, n_bits=8):
    """
    Quantize vertex coordinates from continuous range to discrete integer values.
    
    Args:
        verts (numpy.ndarray): Vertex coordinates in range [-1., 1.]
        n_bits (int): Number of bits for quantization (default: 8)
    
    Returns:
        numpy.ndarray: Quantized vertices as integers in range [0, 2^n_bits - 1]
    
    Example:
        >>> quantize_verts(np.array([-0.5, 0, 0.5]), n_bits=8)
        array([0, 127, 255], dtype=int32)
    """
    min_range = -0.5
    max_range = 0.5
    range_quantize = 2 ** n_bits - 1
    
    # Scale and shift vertices to integer range
    verts_quantize = (verts - min_range) * range_quantize / (max_range - min_range)
    return verts_quantize.astype("int32")


def dequantize_verts(verts, n_bits=8, add_noise=False):
    """
    Convert quantized vertices back to continuous floating-point values.
    
    Args:
        verts (numpy.ndarray): Quantized vertex coordinates
        n_bits (int): Number of bits used for quantization (default: 8)
        add_noise (bool): Whether to add uniform noise for dithering (default: False)
    
    Returns:
        numpy.ndarray: Dequantized vertices in original range
    
    Example:
        >>> dequantize_verts(np.array([0, 127, 255]), n_bits=8)
        array([-0.5, 0., 0.5], dtype=float32)
    """
    min_range = -0.5
    max_range = 0.5
    range_quantize = 2 ** n_bits - 1
    
    verts = verts.astype("float32")
    # Reverse the quantization process
    verts = verts * (max_range - min_range) / range_quantize + min_range
    
    # Add dithering noise if requested
    if add_noise:
        verts += np.random.uniform(size=verts.shape) * (1 / range_quantize)
    
    return verts


def center_vertices(vertices):
    """
    Center vertices by translating bounding box center to origin.
    
    Args:
        vertices (numpy.ndarray): Array of vertex coordinates
    
    Returns:
        tuple: (centered_vertices, translation_vector)
            - centered_vertices: Vertices centered at origin
            - translation_vector: The translation applied to center the vertices
    
    Example:
        >>> vertices = np.array([[1, 2], [3, 4], [5, 6]])
        >>> centered, center = center_vertices(vertices)
    """
    vert_min = vertices.min(axis=0)
    vert_max = vertices.max(axis=0)
    vert_center = 0.5 * (vert_min + vert_max)
    return vertices - vert_center, vert_center


def scale_vertices(vertices):
    """
    Scale vertices so that bounding box diagonal length is 1.
    
    Args:
        vertices (numpy.ndarray): Array of vertex coordinates
    
    Returns:
        tuple: (scaled_vertices, scale_factor)
            - scaled_vertices: Vertices scaled to unit diagonal
            - scale_factor: The scaling factor applied
    
    Example:
        >>> vertices = np.array([[0, 0], [1, 0], [0, 1]])
        >>> scaled, scale = scale_vertices(vertices)
    """
    vert_min = vertices.min(axis=0)
    vert_max = vertices.max(axis=0)
    extents = vert_max - vert_min
    # Calculate diagonal length of bounding box
    scale = np.sqrt(np.sum(extents ** 2))
    return vertices / scale, scale