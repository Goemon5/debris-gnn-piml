#!/usr/bin/env python3
"""
CFD Odor Simulation Results Analysis
This script analyzes OpenFOAM results for GNN training data validation
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import re
from pathlib import Path

def read_openfoam_field(filepath):
    """Read OpenFOAM field file and return values"""
    try:
        with open(filepath, 'r') as f:
            content = f.read()
        
        print(f"DEBUG: File content preview: {content[:500]}...")
        
        # Extract the field data section
        # First try uniform pattern
        uniform_pattern = r'internalField\s+uniform\s+([\d\.\-e\+]+)'
        uniform_match = re.search(uniform_pattern, content)
        
        if uniform_match:
            # Uniform field - single value
            value = float(uniform_match.group(1))
            print(f"DEBUG: Found uniform value: {value}")
            return np.array([value])  # Single uniform value
        else:
            print("DEBUG: Not uniform, looking for nonUniform pattern")
            # Non-uniform field - try both < > and &lt; &gt; formats
            pattern1 = r'internalField\s+nonUniform\s+List<[^>]+>\s*\n(\d+)\s*\(\s*(.*?)\s*\)'
            pattern2 = r'internalField\s+nonUniform\s+List&lt;[^&gt;]+&gt;\s*\n(\d+)\s*\(\s*(.*?)\s*\)'
            
            match = re.search(pattern1, content, re.DOTALL)
            if not match:
                print("DEBUG: Pattern1 failed, trying pattern2")
                match = re.search(pattern2, content, re.DOTALL)
            else:
                print("DEBUG: Pattern1 matched")
            
            if match:
                n_values = int(match.group(1))
                values_str = match.group(2)
                print(f"DEBUG: Found {n_values} values, values_str preview: {values_str[:200]}...")
                
                # Parse values (could be scalars or vectors)
                if '(' in values_str and ')' in values_str:
                    # Vector field (like velocity U)
                    vector_pattern = r'\(([^\)]+)\)'
                    vectors = re.findall(vector_pattern, values_str)
                    if vectors:
                        result = []
                        for v in vectors:
                            components = [float(x) for x in v.split()]
                            result.append(components)
                        print(f"DEBUG: Parsed vector field with shape {np.array(result).shape}")
                        return np.array(result)
                else:
                    # Scalar field (like concentration phi)
                    values = [float(x) for x in values_str.split()]
                    print(f"DEBUG: Parsed scalar field with {len(values)} values")
                    return np.array(values)
            else:
                print("DEBUG: No pattern matched")
        
        return None
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        import traceback
        traceback.print_exc()
        return None

def analyze_field_basic(data, field_name, time_point):
    """Basic analysis of field data"""
    if data is None:
        return None
    
    print(f"\n=== {field_name} at t={time_point} ===")
    
    if data.ndim == 1:
        # Scalar field
        print(f"Data shape: {data.shape}")
        print(f"Min value: {np.min(data):.6e}")
        print(f"Max value: {np.max(data):.6e}")
        print(f"Mean value: {np.mean(data):.6e}")
        print(f"Std value: {np.std(data):.6e}")
        
        # Check for NaN/inf
        n_nan = np.sum(np.isnan(data))
        n_inf = np.sum(np.isinf(data))
        print(f"NaN values: {n_nan}")
        print(f"Inf values: {n_inf}")
        
        # Distribution analysis
        non_zero = np.sum(data > 1e-10)
        print(f"Non-zero values: {non_zero}/{len(data)} ({100*non_zero/len(data):.1f}%)")
        
        return {
            'shape': data.shape,
            'min': np.min(data),
            'max': np.max(data),
            'mean': np.mean(data),
            'std': np.std(data),
            'nan_count': n_nan,
            'inf_count': n_inf,
            'nonzero_fraction': non_zero/len(data)
        }
    
    elif data.ndim == 2:
        # Vector field
        print(f"Data shape: {data.shape}")
        
        # Magnitude
        if data.shape[1] == 3:  # 3D vectors
            magnitude = np.sqrt(np.sum(data**2, axis=1))
            print(f"Magnitude - Min: {np.min(magnitude):.6e}, Max: {np.max(magnitude):.6e}")
            print(f"Magnitude - Mean: {np.mean(magnitude):.6e}")
        
        for i in range(data.shape[1]):
            component = data[:, i]
            print(f"Component {i} - Min: {np.min(component):.6e}, Max: {np.max(component):.6e}")
            
        # Check for NaN/inf in all components
        n_nan = np.sum(np.isnan(data))
        n_inf = np.sum(np.isinf(data))
        print(f"NaN values: {n_nan}")
        print(f"Inf values: {n_inf}")
        
        return {
            'shape': data.shape,
            'nan_count': n_nan,
            'inf_count': n_inf
        }

def analyze_concentration_physics(phi_data, odor_source_center=(7.5, 7.5, 0.5)):
    """Analyze concentration field for physical validity"""
    if phi_data is None or phi_data.ndim != 1:
        return None
    
    print(f"\n=== Concentration Physics Analysis ===")
    
    # Basic checks
    max_concentration = np.max(phi_data)
    min_concentration = np.min(phi_data)
    
    print(f"Concentration range: [{min_concentration:.6e}, {max_concentration:.6e}]")
    
    # Check if values are in reasonable range (0 to ~1)
    valid_range = (min_concentration >= -1e-10) and (max_concentration <= 2.0)
    print(f"Valid concentration range (0 to ~2): {valid_range}")
    
    # Check for source strength
    source_values = phi_data[phi_data > 0.9]  # Near source strength
    print(f"Values near source strength (>0.9): {len(source_values)}")
    if len(source_values) > 0:
        print(f"Source values range: [{np.min(source_values):.6e}, {np.max(source_values):.6e}]")
    
    # Check for gradient existence (not all zero or all same)
    unique_values = len(np.unique(phi_data))
    print(f"Number of unique values: {unique_values}")
    
    # Distribution analysis
    very_small = np.sum(phi_data < 1e-8)
    small = np.sum((phi_data >= 1e-8) & (phi_data < 1e-4))
    medium = np.sum((phi_data >= 1e-4) & (phi_data < 0.1))
    large = np.sum(phi_data >= 0.1)
    
    print(f"Value distribution:")
    print(f"  Very small (<1e-8): {very_small} ({100*very_small/len(phi_data):.1f}%)")
    print(f"  Small (1e-8 to 1e-4): {small} ({100*small/len(phi_data):.1f}%)")
    print(f"  Medium (1e-4 to 0.1): {medium} ({100*medium/len(phi_data):.1f}%)")
    print(f"  Large (≥0.1): {large} ({100*large/len(phi_data):.1f}%)")
    
    return {
        'max_concentration': max_concentration,
        'min_concentration': min_concentration,
        'valid_range': valid_range,
        'n_source_cells': len(source_values),
        'n_unique_values': unique_values,
        'distribution': {
            'very_small': very_small/len(phi_data),
            'small': small/len(phi_data),
            'medium': medium/len(phi_data),
            'large': large/len(phi_data)
        }
    }

def main():
    # Analysis setup
    case_dir = "/Users/takeuchidaiki/research/debris-gnn-piml/pattern_01_center"
    
    print("CFD Odor Simulation Analysis")
    print("=" * 50)
    
    # Time points to analyze
    time_points = [0, 5, 10]  # Initial, middle, final
    
    results = {}
    
    for t in time_points:
        print(f"\n{'='*20} Time: {t} s {'='*20}")
        
        # Read velocity field and concentration field
        u_file = f"{case_dir}/{t}/U"
        T_file = f"{case_dir}/{t}/T"  # T field is the concentration field
        
        if os.path.exists(u_file):
            u_data = read_openfoam_field(u_file)
            u_stats = analyze_field_basic(u_data, "Velocity U", t)
            results[f't{t}_U'] = u_stats
        
        if os.path.exists(T_file):
            print(f"Reading file: {T_file}")
            T_data = read_openfoam_field(T_file)
            if T_data is not None:
                T_stats = analyze_field_basic(T_data, "Concentration T", t)
                
                # Detailed physics analysis for concentration
                T_physics = analyze_concentration_physics(T_data)
                results[f't{t}_T'] = {**T_stats, **T_physics} if T_stats else T_physics
            else:
                print(f"Failed to read data from {T_file}")
        else:
            print(f"File does not exist: {T_file}")
    
    # Summary
    print(f"\n{'='*50}")
    print("SUMMARY")
    print(f"{'='*50}")
    
    # Check data quality across time
    all_T_valid = True
    for t in time_points:
        key = f't{t}_T'
        if key in results:
            stats = results[key]
            if stats and (stats.get('nan_count', 0) > 0 or stats.get('inf_count', 0) > 0):
                all_T_valid = False
                print(f"⚠️  Time {t}: Found NaN/Inf in concentration data")
            elif stats and not stats.get('valid_range', False):
                all_T_valid = False
                print(f"⚠️  Time {t}: Concentration values outside valid range")
            else:
                print(f"✅ Time {t}: Concentration data looks good")
    
    print(f"\nOverall data quality: {'GOOD' if all_T_valid else 'NEEDS ATTENTION'}")
    
    return results

if __name__ == "__main__":
    results = main()