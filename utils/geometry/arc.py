"""
This module defines the Arc class which represents circular arc geometry in CAD models.
It inherits from the base Curve class and provides specific functionality for arc operations.
"""

import numpy as np
import math
from geometry.curve import Curve


class Arc(Curve):
    """
    Represents a circular arc in CAD geometry.
    
    An arc is defined by four points: start point, midpoint, center point, and end point.
    This class provides geometric properties and calculations specific to circular arcs.
    
    Attributes:
        type (str): Type identifier set to 'arc'
        is_outer (bool): Flag indicating if this arc is part of an outer boundary
        start (np.array): Starting point coordinates [x, y]
        mid (np.array): Midpoint coordinates on the arc
        center (np.array): Center point coordinates of the circle
        end (np.array): Ending point coordinates [x, y]
        r1 (float): Radius from center to start point
        r2 (float): Radius from center to end point
        radius (float): Average radius of the arc
        start_idx (int): Index of start point in point data
        mid_idx (int): Index of midpoint in point data
        center_idx (int): Index of center point in point data
        end_idx (int): Index of end point in point data
        bbox (list): Bounding box coordinates [min_x, max_x, min_y, max_y]
        bottom_left (np.array): Bottom-left corner of bounding box
    """
    
    def __init__(self, point_indices, point_data, is_outer):
        """
        Initialize an Arc instance.
        
        Args:
            point_indices (list): List of four point indices [start, mid, center, end]
            point_data (np.array): Array containing all point coordinates
            is_outer (bool): True if this arc is part of an outer boundary
            
        Raises:
            AssertionError: If point_indices doesn't contain exactly 4 indices
            AssertionError: If point_data is None
        """
        assert len(point_indices) == 4, "Arc must be defined by 3 points"
        assert point_data is not None, "Point data cannot be None"
        
        super(Arc, self).__init__(point_indices, point_data)
        self.type = 'arc'
        self.is_outer = is_outer
        
        # Extract geometric points from point data
        self.start = self.point_geom[0, :]
        self.mid = self.point_geom[1, :]
        self.center = self.point_geom[2, :]
        self.end = self.point_geom[3, :]

        # Calculate radii
        self.r1 = math.sqrt((self.start[0] - self.center[0])**2 + 
                           (self.start[1] - self.center[1])**2)
        self.r2 = math.sqrt((self.end[0] - self.center[0])**2 + 
                           (self.end[1] - self.center[1])**2)
        self.radius = (self.r1 + self.r2) / 2

        # Store point indices
        self.start_idx = point_indices[0]
        self.mid_idx = point_indices[1]
        self.center_idx = point_indices[2]
        self.end_idx = point_indices[3]

        # Calculate bounding box
        self.bbox = self.verts_to_bbox(np.vstack([self.start, self.end, self.mid]))
        self.bottom_left = np.array([self.bbox[0], self.bbox[2]])