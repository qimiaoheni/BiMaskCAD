"""
This module defines the Line class which represents line segments in CAD models.
Lines are fundamental geometric elements used in sketch construction.
"""

import numpy as np
from geometry.curve import Curve


class Line(Curve):
    """
    Represents a line segment in CAD geometry.
    
    Inherits from Curve base class and provides specific functionality
    for line segments defined by two endpoints.
    """
    
    def __init__(self, point_indices, point_data, is_outer):
        """
        Initialize a Line object with two endpoints.
        
        Args:
            point_indices (list): Indices of the two points defining the line
            point_data: Geometric data containing point coordinates
            is_outer (bool): Whether this line is part of an outer boundary
        
        Raises:
            AssertionError: If not exactly two points are provided
        """
        # Validate that exactly two points define a line
        assert len(point_indices) == 2, "Line must be defined by two points"
        assert point_data is not None
        
        # Initialize parent Curve class
        super(Line, self).__init__(point_indices, point_data)
        
        # Extract geometric properties
        pt0 = self.point_geom[0, :]  # First endpoint coordinates
        pt1 = self.point_geom[1, :]  # Second endpoint coordinates
        
        # Set line-specific properties
        self.type = 'line'           # Geometry type identifier
        self.start = pt0             # Starting point coordinates
        self.end = pt1               # Ending point coordinates
        self.start_idx = point_indices[0]  # Index of starting point
        self.end_idx = point_indices[1]    # Index of ending point
        self.is_outer = is_outer     # Boundary type flag
        
        # Calculate bounding box for collision detection and spatial queries
        self.bbox = self.verts_to_bbox(np.vstack([pt0, pt1]))
        
        # Store bottom-left corner of bounding box for spatial indexing
        self.bottom_left = np.array([self.bbox[0], self.bbox[2]])