#!/usr/bin/env python3
"""
Test script for VtkToGraphConverter
"""
import os
import sys
from vtk_to_graph_converter import VtkToGraphConverter

def test_converter():
    """Test the VTK to graph converter with basic validation."""
    
    # Test parameters
    input_file = 'workspace_10000.vtk'
    output_file = 'test_graph_data.pt'
    
    print("Testing VTK to Graph Converter")
    print("-" * 40)
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"❌ Input file '{input_file}' not found.")
        print("Please ensure the VTK file is in the current directory.")
        return False
    
    try:
        # Initialize converter
        converter = VtkToGraphConverter(vtk_filepath=input_file)
        
        # Run conversion
        converter.convert_and_save(output_path=output_file)
        
        # Verify output file was created
        if os.path.exists(output_file):
            file_size = os.path.getsize(output_file)
            print(f"✅ Successfully created output file: {output_file}")
            print(f"   File size: {file_size:,} bytes")
            
            # Clean up test file
            os.remove(output_file)
            print(f"   Cleaned up test file")
            
            return True
        else:
            print(f"❌ Output file was not created")
            return False
            
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        return False

if __name__ == '__main__':
    success = test_converter()
    sys.exit(0 if success else 1)