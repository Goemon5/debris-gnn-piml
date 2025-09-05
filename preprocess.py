#!/usr/bin/env python3
"""
OpenFOAM to PyTorch Geometric Graph Converter

This script converts OpenFOAM simulation data directly from case directories
to PyTorch Geometric graph format for GNN training.

Usage:
    python preprocess.py <case_directory> <output_path> [options]

Example:
    python preprocess.py ./cavity ./output/cavity_graph.pt
    python preprocess.py ./cavity ./output/cavity_graph.pt --use-vertices
"""

import os
import re
import argparse
import numpy as np
import torch
from torch_geometric.data import Data
from typing import Dict, List, Tuple, Optional, Any
from tqdm import tqdm
import warnings


class OpenFOAMReader:
    """OpenFOAMのケースディレクトリから必要なデータを読み込むクラス"""
    
    def __init__(self, case_path: str):
        """
        Args:
            case_path: OpenFOAMケースディレクトリのパス
        """
        self.case_path = case_path
        self.polymesh_path = os.path.join(case_path, "constant", "polyMesh")
        self._validate_case_directory()
        
    def _validate_case_directory(self):
        """ケースディレクトリの妥当性を検証"""
        if not os.path.exists(self.case_path):
            raise FileNotFoundError(f"Case directory not found: {self.case_path}")
        if not os.path.exists(self.polymesh_path):
            raise FileNotFoundError(f"polyMesh directory not found: {self.polymesh_path}")
            
        required_files = ["points", "faces", "owner", "neighbour", "boundary"]
        for file in required_files:
            file_path = os.path.join(self.polymesh_path, file)
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Required file not found: {file_path}")
    
    def read_points(self) -> np.ndarray:
        """pointsファイルから頂点座標を読み込む"""
        file_path = os.path.join(self.polymesh_path, "points")
        
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        # Find the line with the number of points
        for i, line in enumerate(lines):
            if line.strip().isdigit():
                n_points = int(line.strip())
                start_idx = i + 2  # Skip the number line and opening parenthesis
                break
        
        points = []
        for i in range(start_idx, start_idx + n_points):
            line = lines[i].strip()
            # Remove parentheses and split
            coords = line.replace('(', '').replace(')', '').split()
            points.append([float(x) for x in coords])
        
        return np.array(points)
    
    def read_faces(self) -> List[List[int]]:
        """facesファイルから面情報を読み込む"""
        file_path = os.path.join(self.polymesh_path, "faces")
        
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        # Find the line with the number of faces
        for i, line in enumerate(lines):
            if line.strip().isdigit():
                n_faces = int(line.strip())
                start_idx = i + 2
                break
        
        faces = []
        for i in range(start_idx, start_idx + n_faces):
            line = lines[i].strip()
            # Parse face format: n(v1 v2 v3 ...) where n is number of vertices
            match = re.match(r'(\d+)\(([\d\s]+)\)', line)
            if match:
                vertex_list = [int(x) for x in match.group(2).split()]
                faces.append(vertex_list)
        
        return faces
    
    def read_owner_neighbour(self) -> Tuple[np.ndarray, np.ndarray]:
        """ownerとneighbourファイルからセル接続情報を読み込む"""
        owner = self._read_label_list(os.path.join(self.polymesh_path, "owner"))
        neighbour = self._read_label_list(os.path.join(self.polymesh_path, "neighbour"))
        return owner, neighbour
    
    def _read_label_list(self, file_path: str) -> np.ndarray:
        """OpenFOAMのlabelListファイルを読み込む"""
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        # Find the line with the number of elements
        for i, line in enumerate(lines):
            if line.strip().isdigit():
                n_elements = int(line.strip())
                start_idx = i + 2
                break
        
        values = []
        for i in range(start_idx, start_idx + n_elements):
            values.append(int(lines[i].strip()))
        
        return np.array(values)
    
    def read_boundary(self) -> Dict[str, Dict[str, Any]]:
        """boundaryファイルから境界情報を読み込む"""
        file_path = os.path.join(self.polymesh_path, "boundary")
        
        with open(file_path, 'r') as f:
            content = f.read()
        
        # Simple parser for boundary dictionary
        boundaries = {}
        
        # Find all boundary patches
        pattern = r'(\w+)\s*\{[^}]*type\s+(\w+);[^}]*nFaces\s+(\d+);[^}]*startFace\s+(\d+);[^}]*\}'
        matches = re.findall(pattern, content, re.MULTILINE | re.DOTALL)
        
        for match in matches:
            name, patch_type, n_faces, start_face = match
            boundaries[name] = {
                'type': patch_type,
                'nFaces': int(n_faces),
                'startFace': int(start_face)
            }
        
        return boundaries
    
    def read_transport_properties(self) -> Dict[str, float]:
        """transportPropertiesファイルから物性値を読み込む"""
        file_path = os.path.join(self.case_path, "constant", "transportProperties")
        
        properties = {}
        
        if not os.path.exists(file_path):
            warnings.warn(f"transportProperties not found at {file_path}, using default values")
            return {'nu': 1e-6}  # Default kinematic viscosity
        
        with open(file_path, 'r') as f:
            content = f.read()
        
        # Extract nu (kinematic viscosity)
        nu_match = re.search(r'nu\s+\[.*?\]\s+([\d.e-]+)', content)
        if nu_match:
            properties['nu'] = float(nu_match.group(1))
        else:
            properties['nu'] = 1e-6  # Default value
        
        return properties
    
    def read_field(self, time_dir: str, field_name: str) -> np.ndarray:
        """指定時刻の場のデータを読み込む"""
        file_path = os.path.join(self.case_path, time_dir, field_name)
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Field file not found: {file_path}")
        
        with open(file_path, 'r') as f:
            content = f.read()
        
        # Find internal field
        internal_match = re.search(r'internalField\s+(?:uniform\s+)?(.*?);', content, re.DOTALL)
        if not internal_match:
            raise ValueError(f"Could not parse internal field from {file_path}")
        
        field_data = internal_match.group(1).strip()
        
        # Check if uniform field
        if 'nonuniform' in content:
            # Parse list of values
            list_match = re.search(r'List<.*?>\s*(\d+)\s*\((.*?)\)', field_data, re.DOTALL)
            if list_match:
                n_values = int(list_match.group(1))
                values_str = list_match.group(2)
                
                # Parse vector or scalar values
                if '(' in values_str:  # Vector field
                    values = []
                    for match in re.finditer(r'\(([\d.e-]+)\s+([\d.e-]+)\s+([\d.e-]+)\)', values_str):
                        values.append([float(match.group(1)), float(match.group(2)), float(match.group(3))])
                else:  # Scalar field
                    values = [float(x) for x in values_str.split()]
                
                return np.array(values)
        else:
            # Uniform field
            if '(' in field_data:  # Vector
                coords = re.findall(r'[\d.e-]+', field_data)
                value = [float(x) for x in coords[:3]]
            else:  # Scalar
                value = float(re.findall(r'[\d.e-]+', field_data)[0])
            
            # Need to know number of cells to create array
            # Read from owner file to get number of cells
            owner = self._read_label_list(os.path.join(self.polymesh_path, "owner"))
            n_cells = np.max(owner) + 1
            
            if isinstance(value, list):
                return np.tile(value, (n_cells, 1))
            else:
                return np.full(n_cells, value)
    
    def get_latest_time(self) -> str:
        """ケースディレクトリから最新の時刻ディレクトリを取得"""
        time_dirs = []
        for item in os.listdir(self.case_path):
            if os.path.isdir(os.path.join(self.case_path, item)):
                try:
                    time_value = float(item)
                    time_dirs.append(item)
                except ValueError:
                    continue
        
        if not time_dirs:
            raise ValueError("No time directories found in case directory")
        
        # Sort by numerical value and return the latest
        time_dirs.sort(key=float)
        return time_dirs[-1]


class OpenFOAMToGraphConverter:
    """OpenFOAMデータをPyTorch Geometricのグラフ形式に変換するクラス"""
    
    def __init__(self, case_path: str, use_vertices: bool = False):
        """
        Args:
            case_path: OpenFOAMケースディレクトリのパス
            use_vertices: Trueの場合、頂点をノードとして使用（デフォルトはセル中心）
        """
        self.case_path = case_path
        self.use_vertices = use_vertices
        self.reader = OpenFOAMReader(case_path)
        
    def _compute_cell_centers(self, points: np.ndarray, faces: List[List[int]], 
                             owner: np.ndarray) -> np.ndarray:
        """セル中心座標を計算"""
        n_cells = np.max(owner) + 1
        cell_centers = np.zeros((n_cells, 3))
        cell_point_counts = np.zeros(n_cells)
        
        print("Computing cell centers...")
        for face_id, face_vertices in enumerate(tqdm(faces, desc="Processing faces")):
            # Compute face center
            face_points = points[face_vertices]
            face_center = np.mean(face_points, axis=0)
            
            # Add to owner cell
            owner_cell = owner[face_id]
            cell_centers[owner_cell] += face_center
            cell_point_counts[owner_cell] += 1
        
        # Average the centers
        for i in range(n_cells):
            if cell_point_counts[i] > 0:
                cell_centers[i] /= cell_point_counts[i]
        
        return cell_centers
    
    def _build_cell_graph(self, owner: np.ndarray, neighbour: np.ndarray) -> torch.Tensor:
        """セルベースのグラフのエッジを構築"""
        edges = []
        n_cells = np.max(owner) + 1
        
        # Internal faces create edges between owner and neighbour cells
        for face_id in range(len(neighbour)):
            owner_cell = owner[face_id]
            neighbour_cell = neighbour[face_id]
            
            # Validate cell indices
            if owner_cell < n_cells and neighbour_cell < n_cells:
                edges.append([owner_cell, neighbour_cell])
                edges.append([neighbour_cell, owner_cell])  # Bidirectional
        
        return torch.tensor(edges, dtype=torch.long).T
    
    def _build_vertex_graph(self, faces: List[List[int]]) -> torch.Tensor:
        """頂点ベースのグラフのエッジを構築"""
        edges_set = set()
        
        print("Building vertex graph edges...")
        for face in tqdm(faces, desc="Processing faces"):
            # Create edges between all vertices in a face
            for i in range(len(face)):
                for j in range(i + 1, len(face)):
                    v1, v2 = face[i], face[j]
                    if v1 != v2:
                        edges_set.add((min(v1, v2), max(v1, v2)))
        
        # Convert to edge list
        edges = []
        for v1, v2 in edges_set:
            edges.append([v1, v2])
            edges.append([v2, v1])  # Bidirectional
        
        return torch.tensor(edges, dtype=torch.long).T
    
    def _create_boundary_flags(self, boundaries: Dict[str, Dict], 
                               owner: np.ndarray, neighbour: np.ndarray) -> np.ndarray:
        """境界条件フラグを作成（ワンホットエンコーディング）"""
        n_cells = np.max(owner) + 1
        boundary_types = list(boundaries.keys())
        n_boundary_types = len(boundary_types)
        
        # Initialize flags (all zeros)
        boundary_flags = np.zeros((n_cells, n_boundary_types))
        
        # Mark boundary cells
        for i, (name, info) in enumerate(boundaries.items()):
            start_face = info['startFace']
            n_faces = info['nFaces']
            
            for face_id in range(start_face, start_face + n_faces):
                if face_id < len(owner):
                    cell_id = owner[face_id]
                    boundary_flags[cell_id, i] = 1.0
        
        return boundary_flags
    
    def _compute_edge_features(self, edge_index: torch.Tensor, 
                              positions: torch.Tensor) -> torch.Tensor:
        """エッジ特徴量（相対ベクトルと距離）を計算"""
        edge_features = []
        
        for i in range(edge_index.shape[1]):
            src, dst = edge_index[:, i]
            relative_vec = positions[dst] - positions[src]
            distance = torch.norm(relative_vec)
            
            # Combine relative vector and distance
            edge_feat = torch.cat([relative_vec, distance.unsqueeze(0)])
            edge_features.append(edge_feat)
        
        return torch.stack(edge_features)
    
    def convert(self, output_path: str):
        """OpenFOAMデータをグラフ形式に変換して保存"""
        print("=" * 60)
        print("OpenFOAM to PyTorch Geometric Converter")
        print("=" * 60)
        
        # Step 1: Read mesh data
        print("\n1. Reading mesh data...")
        points = self.reader.read_points()
        faces = self.reader.read_faces()
        owner, neighbour = self.reader.read_owner_neighbour()
        boundaries = self.reader.read_boundary()
        
        print(f"   Points: {len(points)}")
        print(f"   Faces: {len(faces)}")
        print(f"   Cells: {np.max(owner) + 1}")
        print(f"   Boundaries: {list(boundaries.keys())}")
        
        # Step 2: Determine node positions and build graph
        print("\n2. Building graph structure...")
        
        if self.use_vertices:
            # Use vertices as nodes
            positions = torch.tensor(points, dtype=torch.float32)
            edge_index = self._build_vertex_graph(faces)
            n_nodes = len(points)
            print(f"   Using vertex-based graph with {n_nodes} nodes")
        else:
            # Use cell centers as nodes
            cell_centers = self._compute_cell_centers(points, faces, owner)
            positions = torch.tensor(cell_centers, dtype=torch.float32)
            edge_index = self._build_cell_graph(owner, neighbour)
            n_nodes = len(cell_centers)
            print(f"   Using cell-based graph with {n_nodes} nodes")
        
        print(f"   Edges: {edge_index.shape[1]}")
        
        # Step 3: Create node features
        print("\n3. Creating node features...")
        
        # 3.1: Boundary flags
        if not self.use_vertices:
            boundary_flags = self._create_boundary_flags(boundaries, owner, neighbour)
            boundary_flags_tensor = torch.tensor(boundary_flags, dtype=torch.float32)
            print(f"   Boundary flags shape: {boundary_flags_tensor.shape}")
        else:
            # For vertex-based graph, boundary flags would need different approach
            boundary_flags_tensor = torch.zeros((n_nodes, len(boundaries)), dtype=torch.float32)
            warnings.warn("Boundary flags for vertex-based graph not fully implemented")
        
        # 3.2: Transport properties
        properties = self.reader.read_transport_properties()
        nu = properties.get('nu', 1e-6)
        nu_tensor = torch.full((n_nodes, 1), nu, dtype=torch.float32)
        print(f"   Kinematic viscosity: {nu}")
        
        # 3.3: Combine features
        # Features: [x, y, z, boundary_flags..., nu]
        node_features = torch.cat([
            positions,  # 3D coordinates
            boundary_flags_tensor,  # Boundary flags
            nu_tensor  # Kinematic viscosity
        ], dim=1)
        
        print(f"   Node features shape: {node_features.shape}")
        
        # Step 4: Create edge features
        print("\n4. Computing edge features...")
        edge_attr = self._compute_edge_features(edge_index, positions)
        print(f"   Edge features shape: {edge_attr.shape}")
        
        # Step 5: Read target data (latest time step)
        print("\n5. Reading target data...")
        latest_time = self.reader.get_latest_time()
        print(f"   Latest time directory: {latest_time}")
        
        try:
            if not self.use_vertices:
                # For cell-based graph, read cell data directly
                velocity = self.reader.read_field(latest_time, 'U')
                pressure = self.reader.read_field(latest_time, 'p')
                
                # Ensure pressure is 2D
                if len(pressure.shape) == 1:
                    pressure = pressure.reshape(-1, 1)
                
                # Combine as target
                target = torch.tensor(
                    np.concatenate([velocity, pressure], axis=1), 
                    dtype=torch.float32
                )
            else:
                # For vertex-based graph, would need interpolation from cell to vertex
                warnings.warn("Target data for vertex-based graph requires interpolation (not implemented)")
                target = torch.zeros((n_nodes, 4), dtype=torch.float32)
            
            print(f"   Target shape: {target.shape}")
        except Exception as e:
            print(f"   Warning: Could not read target fields: {e}")
            print("   Using zeros as placeholder")
            target = torch.zeros((n_nodes, 4), dtype=torch.float32)
        
        # Step 6: Create PyG Data object
        print("\n6. Creating PyTorch Geometric Data object...")
        data = Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_attr,
            pos=positions,
            y=target
        )
        
        # Step 7: Save
        print(f"\n7. Saving to {output_path}...")
        torch.save(data, output_path)
        
        # Summary
        print("\n" + "=" * 40)
        print("Conversion Complete!")
        print("=" * 40)
        print(f"Graph summary:")
        print(f"  Nodes: {data.x.shape[0]}")
        print(f"  Node features: {data.x.shape[1]}")
        print(f"  Edges: {data.edge_index.shape[1]}")
        print(f"  Edge features: {data.edge_attr.shape[1] if data.edge_attr is not None else 0}")
        print(f"  Target shape: {data.y.shape}")
        print("=" * 40)
        
        return data


def main():
    parser = argparse.ArgumentParser(
        description='Convert OpenFOAM case data to PyTorch Geometric graph format'
    )
    parser.add_argument('case_path', type=str, 
                       help='Path to OpenFOAM case directory')
    parser.add_argument('output_path', type=str,
                       help='Path for output .pt file')
    parser.add_argument('--use-vertices', action='store_true',
                       help='Use vertices as nodes instead of cell centers')
    parser.add_argument('--validate', action='store_true',
                       help='Validate the saved data after conversion')
    
    args = parser.parse_args()
    
    try:
        # Run conversion
        converter = OpenFOAMToGraphConverter(
            case_path=args.case_path,
            use_vertices=args.use_vertices
        )
        data = converter.convert(output_path=args.output_path)
        
        # Optional validation
        if args.validate:
            print("\nValidating saved data...")
            loaded_data = torch.load(args.output_path, weights_only=False)
            print(f"✓ Successfully loaded: {loaded_data}")
            
            # Basic checks
            assert loaded_data.x.shape[0] > 0, "No nodes in graph"
            assert loaded_data.edge_index.shape[1] > 0, "No edges in graph"
            print("✓ Validation passed")
            
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())