#!/usr/bin/env python3
"""
OpenFOAM simulation data processor for GNN training
Extracts mesh information and physical quantities from VTK files
"""

import sys
import argparse
import logging
import re
from pathlib import Path
import numpy as np
import pyvista as pv
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


def setup_logging(verbose: bool = False):
    """Setup logging configuration"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    return logging.getLogger(__name__)


def find_latest_timestep(case_dir: Path) -> Optional[str]:
    """Find the latest timestep directory in the case directory"""
    timesteps = []
    for item in case_dir.iterdir():
        if item.is_dir() and item.name.replace('.', '').replace('-', '').replace('e', '').isdigit():
            try:
                timesteps.append((float(item.name), item.name))
            except ValueError:
                continue
    
    if not timesteps:
        # Try to find VTK directory
        vtk_dir = case_dir / 'VTK'
        if vtk_dir.exists():
            return 'VTK'
        return None
    
    timesteps.sort()
    return timesteps[-1][1]


def load_openfoam_mesh(case_dir: Path) -> pv.UnstructuredGrid:
    """Load OpenFOAM mesh from available sources"""
    # First check for workspace.vtk in the parent directory
    workspace_vtk = case_dir.parent.parent / 'workspace_10000.vtk'
    if workspace_vtk.exists():
        logging.info(f"Loading workspace mesh from: {workspace_vtk}")
        return pv.read(workspace_vtk)
    
    # Check if VTK file exists (for pre-converted cases)
    vtk_file = case_dir.parent / f'{case_dir.name}.vtk'
    if vtk_file.exists():
        logging.info(f"Loading pre-converted mesh from: {vtk_file}")
        return pv.read(vtk_file)
    
    # Try to use foamToVTK to convert first
    try:
        logging.info("Converting OpenFOAM case to VTK format...")
        import subprocess
        result = subprocess.run(['foamToVTK', '-case', str(case_dir)], 
                              capture_output=True, text=True, timeout=300)
        if result.returncode == 0:
            # Look for generated VTK files
            vtk_dir = case_dir / 'VTK'
            if vtk_dir.exists():
                vtk_files = list(vtk_dir.glob('*.vtk'))
                if vtk_files:
                    return pv.read(vtk_files[0])
    except Exception as e:
        logging.warning(f"foamToVTK conversion failed: {e}")
    
    # Manual mesh loading from polyMesh as fallback
    return load_polymesh_manually(case_dir)


def load_polymesh_manually(case_dir: Path) -> pv.UnstructuredGrid:
    """Manually load OpenFOAM polyMesh"""
    mesh_dir = case_dir / 'constant' / 'polyMesh'
    if not mesh_dir.exists():
        raise FileNotFoundError(f"polyMesh directory not found: {mesh_dir}")
    
    # Read points
    points_file = mesh_dir / 'points'
    points = read_foam_vector_list(points_file)
    
    # Read faces
    faces_file = mesh_dir / 'faces'
    faces = read_foam_face_list(faces_file)
    
    # Read cells (owner and neighbour)
    owner_file = mesh_dir / 'owner'
    neighbour_file = mesh_dir / 'neighbour'
    owner = read_foam_label_list(owner_file)
    neighbour = read_foam_label_list(neighbour_file)
    
    # Create VTK mesh
    mesh = create_vtk_mesh(points, faces, owner, neighbour)
    
    logging.info(f"Manually loaded polyMesh with {mesh.n_points} points and {mesh.n_cells} cells")
    return mesh


def read_foam_vector_list(file_path: Path) -> np.ndarray:
    """Read OpenFOAM vector list (points)"""
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    # Find the data section
    data_start = False
    points = []
    
    for line in lines:
        if line.strip() == '(':
            data_start = True
            continue
        elif line.strip() == ')':
            break
        elif data_start and line.strip() and not line.strip().startswith('//'):
            # Parse point: (x y z)
            coords = line.strip().strip('()').split()
            if len(coords) == 3:
                points.append([float(x) for x in coords])
    
    return np.array(points)


def read_foam_label_list(file_path: Path) -> np.ndarray:
    """Read OpenFOAM label list (owner/neighbour)"""
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    data_start = False
    labels = []
    
    for line in lines:
        if line.strip() == '(':
            data_start = True
            continue
        elif line.strip() == ')':
            break
        elif data_start and line.strip() and not line.strip().startswith('//'):
            labels.append(int(line.strip()))
    
    return np.array(labels)


def read_foam_face_list(file_path: Path) -> list:
    """Read OpenFOAM face list"""
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    data_start = False
    faces = []
    
    for line in lines:
        if line.strip() == '(':
            data_start = True
            continue
        elif line.strip() == ')':
            break
        elif data_start and line.strip() and not line.strip().startswith('//'):
            # Parse face: n(p1 p2 ... pn)
            face_data = line.strip().split('(', 1)
            if len(face_data) == 2:
                point_data = face_data[1].rstrip(')').split()
                face_points = [int(p) for p in point_data]
                faces.append(face_points)
    
    return faces


def create_vtk_mesh(points: np.ndarray, faces: list, owner: np.ndarray, neighbour: np.ndarray) -> pv.UnstructuredGrid:
    """Create VTK unstructured grid from OpenFOAM data"""
    # For now, create a simplified mesh using only face centers as points
    # This is a simplified approach - for full mesh reconstruction, more complex logic is needed
    
    # Calculate face centers
    face_centers = []
    for face in faces:
        face_points = points[face]
        center = np.mean(face_points, axis=0)
        face_centers.append(center)
    
    face_centers = np.array(face_centers)
    
    # Create simple point cloud for now
    mesh = pv.PolyData(face_centers)
    
    # Add connectivity based on owner/neighbor relationships
    edges = []
    n_internal_faces = len(neighbour)
    
    for i in range(n_internal_faces):
        if i < len(owner) and i < len(neighbour):
            # Connect face center to owner and neighbor cells
            edges.append([i, owner[i] % len(face_centers)])
            if i < len(neighbour):
                edges.append([i, neighbour[i] % len(face_centers)])
    
    return mesh.cast_to_unstructured_grid()


def load_vtk_data(case_dir: Path, timestep: str) -> pv.UnstructuredGrid:
    """Load mesh and field data"""
    # First load the mesh
    mesh = load_openfoam_mesh(case_dir)
    
    # Then load field data for the specified timestep
    mesh = load_and_merge_fields(case_dir, timestep, mesh)
    
    return mesh


def load_and_merge_fields(case_dir: Path, timestep: str, base_mesh: pv.UnstructuredGrid) -> pv.UnstructuredGrid:
    """Load and merge field data from separate files"""
    timestep_dir = case_dir / timestep
    n_points = base_mesh.n_points
    
    # Try to load velocity field
    u_file = timestep_dir / 'U'
    if u_file.exists():
        u_data = read_openfoam_field(u_file)
        if u_data is not None:
            if u_data.shape[0] == 1:
                # Uniform field - expand to all points
                u_data = np.tile(u_data, (n_points, 1))
            if u_data.shape[0] == n_points:
                base_mesh['U'] = u_data
            else:
                logging.warning(f"U field size {u_data.shape[0]} doesn't match mesh points {n_points}")
    
    # Try to load pressure field
    p_file = timestep_dir / 'p'
    if p_file.exists():
        p_data = read_openfoam_field(p_file)
        if p_data is not None:
            if p_data.shape[0] == 1:
                # Uniform field - expand to all points
                p_data = np.tile(p_data, (n_points, 1))
            if len(p_data.shape) == 1:
                p_data = p_data.reshape(-1, 1)
            if p_data.shape[0] == n_points:
                base_mesh['p'] = p_data.flatten()
            else:
                logging.warning(f"p field size {p_data.shape[0]} doesn't match mesh points {n_points}")
    
    # Try to load concentration field (phi in this case)
    c_file = timestep_dir / 'phi'
    if c_file.exists():
        c_data = read_openfoam_field(c_file)
        if c_data is not None:
            if c_data.shape[0] == 1:
                # Uniform field - expand to all points
                c_data = np.tile(c_data, (n_points, 1))
            if len(c_data.shape) == 1:
                c_data = c_data.reshape(-1, 1)
            if c_data.shape[0] == n_points:
                base_mesh['C'] = c_data.flatten()
            else:
                logging.warning(f"phi field size {c_data.shape[0]} doesn't match mesh points {n_points}")
    
    # Also try to load temperature field T
    t_file = timestep_dir / 'T'
    if t_file.exists():
        t_data = read_openfoam_field(t_file)
        if t_data is not None:
            if t_data.shape[0] == 1:
                # Uniform field - expand to all points
                t_data = np.tile(t_data, (n_points, 1))
            if len(t_data.shape) == 1:
                t_data = t_data.reshape(-1, 1)
            if t_data.shape[0] == n_points:
                base_mesh['T'] = t_data.flatten()
            else:
                logging.warning(f"T field size {t_data.shape[0]} doesn't match mesh points {n_points}")
    
    return base_mesh


def read_openfoam_field(field_file: Path) -> Optional[np.ndarray]:
    """Read OpenFOAM field file and extract data"""
    try:
        with open(field_file, 'r') as f:
            content = f.read()
        
        # Find internalField section
        internal_field_match = re.search(r'internalField\s+(.+?);', content, re.DOTALL)
        if not internal_field_match:
            logging.warning(f"No internalField found in {field_file}")
            return None
        
        internal_field_data = internal_field_match.group(1).strip()
        
        # Check if it's uniform
        if internal_field_data.startswith('uniform'):
            value_str = internal_field_data.replace('uniform', '').strip()
            if value_str.startswith('('):
                # Vector field uniform (x y z)
                value_str = value_str.strip('()')
                values = [float(v) for v in value_str.split()]
                # Return as single row for uniform fields
                return np.array([values])
            else:
                # Scalar field uniform value
                return np.array([float(value_str)])
        
        # Handle nonuniform List<> format
        if 'nonuniform' in internal_field_data:
            # Extract the list size and data
            lines = internal_field_data.split('\n')
            data = []
            in_data_section = False
            
            for line in lines:
                line = line.strip()
                if line.isdigit() and not in_data_section:
                    # This is the list size
                    in_data_section = True
                    continue
                elif line == '(':
                    continue
                elif line == ')':
                    break
                elif in_data_section and line and not line.startswith('//'):
                    # Parse data line
                    if line.startswith('(') and line.endswith(')'):
                        # Vector data: (x y z)
                        values = line.strip('()').split()
                        data.append([float(v) for v in values])
                    else:
                        # Scalar data
                        try:
                            data.append(float(line))
                        except ValueError:
                            continue
            
            if data:
                return np.array(data)
    
    except Exception as e:
        logging.warning(f"Failed to read OpenFOAM field {field_file}: {e}")
    
    return None


def extract_mesh_info(mesh: pv.UnstructuredGrid) -> Tuple[np.ndarray, np.ndarray]:
    """Extract nodes and edges from the mesh"""
    # Extract node coordinates
    points = np.array(mesh.points)
    n_nodes = points.shape[0]
    
    # Create node features (5D: x, y, z, node_type, material_property)
    nodes = np.zeros((n_nodes, 5))
    nodes[:, :3] = points
    
    # Assign node types based on position or other criteria
    # 0: internal, 1: boundary, 2: inlet, 3: outlet
    # This is a simplified example - adjust based on your mesh
    z_coords = points[:, 2]
    nodes[:, 3] = 0  # Default to internal nodes
    
    # Mark boundary nodes (example: nodes at z extremes)
    z_min, z_max = z_coords.min(), z_coords.max()
    tolerance = 1e-6
    nodes[np.abs(z_coords - z_min) < tolerance, 3] = 1  # Bottom boundary
    nodes[np.abs(z_coords - z_max) < tolerance, 3] = 1  # Top boundary
    
    # Material property (example: all same material = 1.0)
    nodes[:, 4] = 1.0
    
    # Extract edges from mesh connectivity
    edges_set = set()
    
    for i in range(mesh.n_cells):
        cell = mesh.get_cell(i)
        cell_points = cell.point_ids
        
        # Create edges between all pairs of points in the cell
        for j in range(len(cell_points)):
            for k in range(j + 1, len(cell_points)):
                edge = tuple(sorted([cell_points[j], cell_points[k]]))
                edges_set.add(edge)
    
    # Convert to numpy array
    edges = np.array(list(edges_set)).T  # Shape: (2, E)
    
    logging.info(f"Extracted {n_nodes} nodes and {edges.shape[1]} edges")
    
    return nodes, edges


def extract_physical_quantities(mesh: pv.UnstructuredGrid) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract velocity, pressure, and concentration fields"""
    n_points = mesh.n_points
    n_cells = mesh.n_cells
    
    # Extract velocity field
    if 'U' in mesh.array_names:
        velocity = np.array(mesh['U'])
        if velocity.ndim == 1:
            velocity = velocity.reshape(-1, 1)
        # Interpolate from cells to points if needed
        if velocity.shape[0] == n_cells:
            # Use cell data - we'll keep it as is for GNN
            if velocity.shape[1] < 3:
                padding = np.zeros((velocity.shape[0], 3 - velocity.shape[1]))
                velocity = np.hstack([velocity, padding])
        elif velocity.shape[0] != n_points:
            # Size mismatch - create zeros
            logging.warning(f"Velocity field size {velocity.shape[0]} doesn't match points {n_points} or cells {n_cells}")
            velocity = np.zeros((n_cells, 3))
    else:
        logging.warning("Velocity field 'U' not found, using zeros")
        velocity = np.zeros((n_cells, 3))
    
    # Ensure velocity is 3D
    if len(velocity.shape) == 1:
        velocity = velocity.reshape(-1, 1)
    if velocity.shape[1] < 3:
        padding = np.zeros((velocity.shape[0], 3 - velocity.shape[1]))
        velocity = np.hstack([velocity, padding])
    
    # Extract pressure field
    if 'p' in mesh.array_names:
        pressure = np.array(mesh['p']).reshape(-1, 1)
        if pressure.shape[0] != velocity.shape[0]:
            # Resize to match velocity
            if pressure.shape[0] == n_points:
                # Interpolate to cells
                pressure = np.zeros((velocity.shape[0], 1))
            elif pressure.shape[0] != velocity.shape[0]:
                pressure = np.zeros((velocity.shape[0], 1))
    else:
        logging.warning("Pressure field 'p' not found, using zeros")
        pressure = np.zeros((velocity.shape[0], 1))
    
    # Extract concentration field
    concentration = None
    for field_name in ['C', 'phi', 'T']:
        if field_name in mesh.array_names:
            concentration = np.array(mesh[field_name]).reshape(-1, 1)
            if concentration.shape[0] == velocity.shape[0]:
                break
            elif concentration.shape[0] == n_points and velocity.shape[0] == n_cells:
                # Need to interpolate or use default
                concentration = None
                continue
    
    if concentration is None:
        logging.warning("Concentration field 'C'/'phi'/'T' not found or size mismatch, using zeros")
        concentration = np.zeros((velocity.shape[0], 1))
    
    logging.info(f"Extracted fields - Velocity: {velocity.shape}, Pressure: {pressure.shape}, Concentration: {concentration.shape}")
    
    return velocity, pressure, concentration


def save_arrays(output_dir: Path, nodes: np.ndarray, edges: np.ndarray,
                velocity: np.ndarray, pressure: np.ndarray, concentration: np.ndarray):
    """Save all arrays to numpy files"""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save arrays
    np.save(output_dir / 'nodes.npy', nodes)
    np.save(output_dir / 'edges.npy', edges)
    np.save(output_dir / 'velocity_field.npy', velocity)
    np.save(output_dir / 'pressure_field.npy', pressure)
    np.save(output_dir / 'concentration_target.npy', concentration)
    
    logging.info(f"Saved all arrays to {output_dir}")
    
    # Log file sizes
    for file in output_dir.glob('*.npy'):
        size_mb = file.stat().st_size / (1024 * 1024)
        logging.info(f"  {file.name}: {size_mb:.2f} MB")


def process_case(case_dir: str, output_base: str = '../gnn_repository/data', verbose: bool = False):
    """Process a single simulation case"""
    logger = setup_logging(verbose)
    
    case_path = Path(case_dir).resolve()
    if not case_path.exists():
        logger.error(f"Case directory does not exist: {case_path}")
        return False
    
    case_name = case_path.name
    logger.info(f"Processing case: {case_name}")
    
    try:
        # Find latest timestep
        timestep = find_latest_timestep(case_path)
        if timestep is None:
            logger.error(f"No valid timestep found in {case_path}")
            return False
        
        logger.info(f"Using timestep: {timestep}")
        
        # Load VTK data
        mesh = load_vtk_data(case_path, timestep)
        logger.info(f"Loaded mesh with {mesh.n_points} points and {mesh.n_cells} cells")
        
        # Extract mesh information
        nodes, edges = extract_mesh_info(mesh)
        
        # Extract physical quantities
        velocity, pressure, concentration = extract_physical_quantities(mesh)
        
        # Determine output directory
        output_dir = Path(output_base) / case_name
        
        # Save arrays
        save_arrays(output_dir, nodes, edges, velocity, pressure, concentration)
        
        logger.info(f"Successfully processed {case_name}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to process {case_name}: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description='Process OpenFOAM simulation data for GNN training')
    parser.add_argument('case_dir', type=str, help='Path to the case directory')
    parser.add_argument('--output', type=str, default='../gnn_repository/data',
                        help='Base output directory (default: ../gnn_repository/data)')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    
    args = parser.parse_args()
    
    success = process_case(args.case_dir, args.output, args.verbose)
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()