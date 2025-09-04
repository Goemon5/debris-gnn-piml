import torch
import pyvista as pv
import numpy as np
from torch_geometric.data import Data
from tqdm import tqdm
from typing import Tuple
import os

class VtkToGraphConverter:
    """
    CFDシミュレーション結果のVTKファイルをPyTorch GeometricのDataオブジェクトに変換するクラス。
    """
    def __init__(self, vtk_filepath: str):
        """
        コンストラクタ。
        Args:
            vtk_filepath (str): 入力となるVTKファイルのパス。
        """
        self.vtk_filepath = vtk_filepath
        self.grid = None
        self.data = None
        self.num_nodes = 0

    def _load_grid(self):
        """VTKファイルをロードし、UnstructuredGridオブジェクトを生成する。"""
        if not os.path.exists(self.vtk_filepath):
            raise FileNotFoundError(f"VTK file not found: {self.vtk_filepath}")
        
        self.grid = pv.read(self.vtk_filepath)
        
        if not isinstance(self.grid, pv.UnstructuredGrid):
            raise ValueError("Input file must contain UNSTRUCTURED_GRID data")
        
        self.num_nodes = self.grid.n_cells
        print(f"Loaded grid with {self.num_nodes} cells")

    def _extract_features(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """ノード特徴量(x)と予測ターゲット(y)を抽出する。"""
        if self.grid is None:
            raise RuntimeError("Grid not loaded. Call _load_grid() first.")
        
        # Check if required cell data exists
        if 'U' not in self.grid.cell_data:
            raise ValueError("Required cell data 'U' (velocity) not found in VTK file")
        if 'p' not in self.grid.cell_data:
            raise ValueError("Required cell data 'p' (pressure) not found in VTK file")
        
        # Extract velocity (3D vector) and pressure (scalar)
        velocity = self.grid.cell_data['U']  # Shape: [num_nodes, 3]
        pressure = self.grid.cell_data['p']  # Shape: [num_nodes]
        
        # Reshape pressure to [num_nodes, 1]
        pressure = pressure.reshape(-1, 1)
        
        # Concatenate velocity and pressure to create features [num_nodes, 4]
        features = np.concatenate([velocity, pressure], axis=1)
        
        # Convert to PyTorch tensors
        x = torch.tensor(features, dtype=torch.float)
        y = x.clone()  # For baseline, target is same as input
        
        print(f"Extracted features with shape: {x.shape}")
        return x, y

    def _extract_positions(self) -> torch.Tensor:
        """ノードの座標(pos)を抽出する。"""
        if self.grid is None:
            raise RuntimeError("Grid not loaded. Call _load_grid() first.")
        
        # Get cell centers as node positions
        cell_centers = self.grid.cell_centers()
        positions = cell_centers.points  # Shape: [num_nodes, 3]
        
        # Convert to PyTorch tensor
        pos = torch.tensor(positions, dtype=torch.float)
        
        print(f"Extracted positions with shape: {pos.shape}")
        return pos

    def _build_edge_index(self) -> torch.Tensor:
        """グラフの接続情報(edge_index)を構築する。"""
        if self.grid is None:
            raise RuntimeError("Grid not loaded. Call _load_grid() first.")
        
        print("Building edge index... This may take a while for large meshes.")
        
        # Use set for faster duplicate checking
        edges_set = set()
        
        # Process in batches for better memory management
        batch_size = 1000
        total_batches = (self.num_nodes + batch_size - 1) // batch_size
        
        print(f"Processing {self.num_nodes} cells in {total_batches} batches...")
        
        for batch_idx in tqdm(range(total_batches), desc="Processing batches"):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, self.num_nodes)
            
            for i in range(start_idx, end_idx):
                try:
                    # Get neighboring cells that share faces
                    neighbors = self.grid.cell_neighbors(i, connections='faces')
                    
                    # Add edges (avoiding duplicates by checking i < j)
                    for j in neighbors:
                        if i < j:  # Avoid duplicate edges
                            edges_set.add((i, j))
                            
                except Exception as e:
                    # Handle potential errors in neighbor finding
                    if batch_idx == 0:  # Only print warning for first batch
                        print(f"Warning: Could not find neighbors for cell {i}: {e}")
                    continue
        
        if not edges_set:
            raise RuntimeError("No edges found. Check if the mesh has proper connectivity.")
        
        # Convert set to list and create bidirectional edges
        edge_list = []
        for i, j in edges_set:
            edge_list.append([i, j])
            edge_list.append([j, i])  # Add both directions for undirected graph
        
        # Convert to numpy array and transpose to get [2, num_edges] shape
        edge_index = np.array(edge_list).T
        
        # Convert to PyTorch tensor
        edge_index = torch.tensor(edge_index, dtype=torch.long)
        
        print(f"Built edge index with shape: {edge_index.shape}")
        print(f"Total unique edges: {len(edges_set)}, Total directed edges: {edge_index.shape[1]}")
        return edge_index

    def convert_and_save(self, output_path: str):
        """
        変換処理全体を実行し、結果をファイルに保存する。
        Args:
            output_path (str): 出力する.ptファイルのパス。
        """
        try:
            print("=" * 50)
            print("VTK to PyTorch Geometric Graph Converter")
            print("=" * 50)
            
            print("1. Loading VTK file...")
            self._load_grid()

            print("\n2. Extracting features and positions...")
            x, y = self._extract_features()
            pos = self._extract_positions()

            print("\n3. Building edge index...")
            edge_index = self._build_edge_index()

            print("\n4. Creating PyG Data object...")
            self.data = Data(x=x, pos=pos, edge_index=edge_index, y=y)

            print(f"\n5. Saving graph data to {output_path}...")
            torch.save(self.data, output_path)

            print("\n" + "=" * 30)
            print("Conversion Complete!")
            print("=" * 30)
            print(f"Graph data summary:")
            print(f"  Nodes: {self.data.x.shape[0]}")
            print(f"  Edges: {self.data.edge_index.shape[1]}")
            print(f"  Node features: {self.data.x.shape[1]}")
            print(f"  Node positions: {self.data.pos.shape}")
            print(f"  Target shape: {self.data.y.shape}")
            print("=" * 30)
            
        except Exception as e:
            print(f"\nError during conversion: {e}")
            raise

if __name__ == '__main__':
    # --- ユーザー設定 ---
    INPUT_VTK_PATH = 'workspace_10000.vtk'  # ユーザー提供のファイル
    OUTPUT_GRAPH_PATH = 'graph_data_baseline.pt'
    # --------------------

    try:
        converter = VtkToGraphConverter(vtk_filepath=INPUT_VTK_PATH)
        converter.convert_and_save(output_path=OUTPUT_GRAPH_PATH)
        
        # Optional: Load and verify the saved data
        print("\nVerifying saved data...")
        loaded_data = torch.load(OUTPUT_GRAPH_PATH, weights_only=False)
        print(f"Successfully loaded graph data: {loaded_data}")
        
    except Exception as e:
        print(f"Conversion failed: {e}")
        print("Please check that:")
        print(f"1. Input file '{INPUT_VTK_PATH}' exists")
        print("2. The VTK file contains UNSTRUCTURED_GRID data")
        print("3. Cell data 'U' (velocity) and 'p' (pressure) are present")