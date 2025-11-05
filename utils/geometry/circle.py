"""
This module defines the Circle class which represents circular curves in CAD models.
It inherits from the base Curve class and provides circle-specific geometric operations.
"""

import numpy as np
from geometry.curve import Curve


class Circle(Curve):
    """
    A class representing circular curves in CAD models.
    
    Inherits from the base Curve class and provides specialized functionality
    for circle geometry including center point, radius calculation, and bounding boxes.
    """
    
    def __init__(self, point_indices, point_data, is_outer):
        """
        Initialize a Circle instance.
        
        Args:
            point_indices (list): Indices of points defining the circle (center and radius)
            point_data (numpy.ndarray): Array containing point coordinate data
            is_outer (bool): Flag indicating if this circle is part of an outer loop
        
        Raises:
            AssertionError: If circle is not defined by exactly 2 points
        """
        # Validate input parameters
        assert len(point_indices) == 2, "Circle must be defined by 2 points"
        assert point_data is not None, "Point data cannot be None"
        
        # Initialize parent Curve class
        super(Circle, self).__init__(point_indices, point_data)
        
        # Set circle-specific properties
        self.type = 'circle'
        self.center = self.point_geom[0, :]  # Center point coordinates
        self.radius = self.point_geom[1, 0]   # Circle radius
        self.center_idx = point_indices[0]    # Index of center point
        self.radius_idx = point_indices[1]     # Index of radius point
        self.is_outer = is_outer               # Outer loop flag
        
        # Calculate four cardinal points on the circle circumference
        self.pt1 = np.array([self.center[0], self.center[1] + self.radius])  # Top point
        self.pt2 = np.array([self.center[0], self.center[1] - self.radius])  # Bottom point
        self.pt3 = np.array([self.center[0] + self.radius, self.center[1]])  # Right point
        self.pt4 = np.array([self.center[0] - self.radius, self.center[1]])  # Left point
        
        # Calculate bounding box from the four cardinal points
        self.bbox = self.verts_to_bbox(np.vstack([self.pt1, self.pt2, self.pt3, self.pt4]))
        
        # Extract bottom-left corner of bounding box
        self.bottom_left = np.array([self.bbox[0], self.bbox[2]])