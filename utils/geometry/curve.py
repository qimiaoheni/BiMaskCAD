"""
This module defines the base Curve class for handling geometric curves in CAD systems.
It provides basic functionality for point management and bounding box calculations.
"""

import math


class Curve():
    """
    Base class representing a geometric curve in CAD modeling.
    
    This class serves as the foundation for different types of curves (lines, arcs, circles)
    and provides common functionality for point management and spatial calculations.
    
    Attributes:
        point_indices (list): Indices of points that define the curve
        point_geom (numpy.ndarray): Geometric coordinates of the curve points
    """
    
    def __init__(self, point_indices, point_data):
        """
        Initialize a Curve instance with point indices and geometric data.
        
        Args:
            point_indices (list): List of indices pointing to the curve's defining points
            point_data (numpy.ndarray): Array containing all available point coordinates
        """
        self.point_indices = point_indices
        # Extract only the x,y coordinates from point data (ignore z-coordinate if present)
        self.point_geom = point_data[point_indices, 0:2]

    def verts_to_bbox(self, verts):
        """
        Calculate the bounding box for a set of vertices.
        
        This method computes the axis-aligned bounding box (AABB) that contains
        all the provided vertices. The bounding box is represented as:
        [min_x, max_x, min_y, max_y]
        
        Args:
            verts (list): List of vertices, where each vertex is a tuple/list of (x, y) coordinates
            
        Returns:
            list: Bounding box coordinates [min_x, max_x, min_y, max_y]
            
        Example:
            >>> curve = Curve([0, 1], point_data)
            >>> vertices = [(0, 0), (10, 5), (5, 10)]
            >>> bbox = curve.verts_to_bbox(vertices)
            >>> print(bbox)
            [0, 10, 0, 10]
        """
        # Extract x and y coordinates separately
        xs = [v[0] for v in verts]
        ys = [v[1] for v in verts]
        
        # Calculate bounding box boundaries
        bbox = [min(xs), max(xs), min(ys), max(ys)]
        return bbox