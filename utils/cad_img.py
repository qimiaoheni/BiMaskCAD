"""
This module provides functionality for rendering CAD models from STEP/STP files into PNG images.
It uses the OpenCASCADE (OCC) library for 3D visualization and rendering.
"""

import argparse
from OCC.Core.Graphic3d import *
from OCC.Display.OCCViewer import Viewer3d
from OCC.Extend.DataExchange import read_step_file
from OCC.Extend.TopologyUtils import TopologyExplorer
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_RGB, Quantity_NOC_WHITE
from OCC.Core.V3d import V3d_DirectionalLight
from OCC.Core.gp import gp_Dir
from glob import glob
import pathlib
from tqdm import tqdm
from PIL import Image


def render(shape, filename, width=1024, height=768, face_color_rgb=(0.15, 0.25, 0.25), 
           edge_color_rgb=(0, 0, 0), show_face_boundary=True):
    """
    Render a CAD shape into a PNG image using OpenCASCADE viewer.
    
    Args:
        shape: CAD shape object to render
        filename: Output file path for the rendered image
        width: Image width in pixels (default: 1024)
        height: Image height in pixels (default: 768)
        face_color_rgb: RGB color for faces (default: teal-like color)
        edge_color_rgb: RGB color for edges (default: black)
        show_face_boundary: Whether to show face boundaries (default: True)
    """
    # Initialize 3D viewer
    viewer = Viewer3d()
    viewer.Create(phong_shading=True, create_default_lights=True)
    viewer.set_bg_gradient_color([255, 255, 255], [255, 255, 255])
    viewer.SetModeShaded()
    viewer.hide_triedron()
    viewer.EnableAntiAliasing()
    
    # Configure directional lighting
    dir_light = V3d_DirectionalLight(gp_Dir(0, 0.5, -1), Quantity_Color(Quantity_NOC_WHITE))
    dir_light.SetEnabled(True)
    dir_light.SetIntensity(500.0)
    viewer.Viewer.AddLight(dir_light)
    viewer.Viewer.SetLightOn()

    # Configure rendering settings
    viewer.default_drawer.EnableDrawHiddenLine()
    viewer.default_drawer.SetFaceBoundaryDraw(show_face_boundary)
    
    # Improve rendering quality
    ais_context = viewer.GetContext()
    dc = ais_context.DeviationCoefficient()
    da = ais_context.DeviationAngle()
    factor = 10
    ais_context.SetDeviationCoefficient(dc / factor)
    ais_context.SetDeviationAngle(da / factor)
    
    # Extract and display faces and edges
    topexp = TopologyExplorer(shape)
    
    # Display all faces with specified color
    for face in topexp.faces():
        if face is not None:
            viewer.DisplayShape(face, color=Quantity_Color(*face_color_rgb, Quantity_TOC_RGB))
    
    # Display all edges with specified color
    for edge in topexp.edges():
        if edge is not None:
            viewer.DisplayShape(edge, color=Quantity_Color(*edge_color_rgb, Quantity_TOC_RGB))
    
    # Finalize rendering
    viewer.FitAll()
    viewer.SetSize(width, height)
    viewer.View.Dump(str(filename))


def main():
    """
    Main function for batch CAD model rendering.
    
    Processes all STEP/STP files in the input directory and renders them as PNG images.
    """
    parser = argparse.ArgumentParser(description="CAD Model Rendering Tool")
    parser.add_argument("--input_dir", type=str, required=True, 
                       help="Input folder containing STP/STEP files")
    parser.add_argument("--output_dir", type=str, required=True, 
                       help="Output folder for PNG images")
    parser.add_argument("--width", type=int, default=1024, 
                       help="Width of output images in pixels")
    parser.add_argument("--height", type=int, default=768, 
                       help="Height of output images in pixels")
    
    args = parser.parse_args()
    
    # Find all CAD folders and STEP/STP files
    files = []
    cad_folders = sorted(glob(args.input_dir + '/*/'))
    
    for folder in cad_folders:
        input_path = pathlib.Path(folder)
        files += list(input_path.glob("*.st*p"))
    
    # Create output directory if it doesn't exist
    output_path = pathlib.Path(args.output_dir)
    if not output_path.exists():
        output_path.mkdir(parents=True, exist_ok=True)
    
    # Process each CAD file
    print(f"Found {len(files)} CAD files to render...")
    
    for file_path in tqdm(files, desc="Rendering CAD models"):
        try:
            # Read STEP file and render to PNG
            shape = read_step_file(str(file_path))
            output_filename = output_path.joinpath(file_path.stem + ".png")
            render(shape, output_filename, args.width, args.height)
        except Exception as e:
            print(f"Error processing {file_path}: {str(e)}")
            continue
    
    print(f"Rendering completed. Images saved to {args.output_dir}")


if __name__ == "__main__":
    """
    Entry point for CAD image rendering script.
    """
    main()