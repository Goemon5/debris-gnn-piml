# VTK to PyTorch Geometric Graph Converter

CFDシミュレーション結果のVTKファイルをPyTorch Geometric用のグラフデータに変換するPythonスクリプトです。

## 概要

このプロジェクトは、非構造格子CFDシミュレーションの結果（VTKファイル）を読み込み、PyTorch Geometric (PyG) ライブラリで直接利用可能なグラフデータ構造に変換します。PI-GNN研究におけるデータ前処理のベースラインとして設計されています。

## 必要な依存関係

```bash
pip install -r requirements.txt
```

または個別にインストール：

```bash
pip install torch torch-geometric pyvista numpy tqdm
```

## 使用方法

### 基本的な使用法

```python
from vtk_to_graph_converter import VtkToGraphConverter

# コンバーターを初期化
converter = VtkToGraphConverter(vtk_filepath='workspace_10000.vtk')

# 変換実行と保存
converter.convert_and_save(output_path='graph_data_baseline.pt')
```

### コマンドラインから実行

```bash
python vtk_to_graph_converter.py
```

### テスト実行

```bash
python test_converter.py
```

## 入力要件

- **ファイル形式**: VTK (.vtk)
- **データセットタイプ**: UNSTRUCTURED_GRID
- **必須セルデータ**:
  - `U`: 流速ベクトル (3次元)
  - `p`: 圧力 (スカラー, 1次元)

## 出力仕様

生成される `torch_geometric.data.Data` オブジェクトには以下の属性が含まれます：

- `x`: ノード特徴量テンソル `[num_nodes, 4]` (流速3次元 + 圧力1次元)
- `edge_index`: グラフ接続性テンソル `[2, num_edges]`
- `pos`: ノード3次元座標テンソル `[num_nodes, 3]`
- `y`: 予測ターゲットテンソル `[num_nodes, 4]` (ベースラインではxと同じ)

## クラス構造

### VtkToGraphConverter

CFDデータをグラフデータに変換するメインクラス。

#### メソッド

- `__init__(vtk_filepath: str)`: コンストラクタ
- `convert_and_save(output_path: str)`: 変換処理実行と保存
- `_load_grid()`: VTKファイル読み込み
- `_extract_features()`: ノード特徴量抽出
- `_extract_positions()`: ノード座標抽出
- `_build_edge_index()`: グラフ接続情報構築

## 処理フロー

1. **VTKファイル読み込み**: PyVistaを使用してUnstructuredGridとして読み込み
2. **特徴量抽出**: セルデータから流速と圧力を取得し結合
3. **座標抽出**: セル中心座標を取得
4. **接続情報構築**: 面を共有するセル間にエッジを作成
5. **データオブジェクト生成**: PyG Dataオブジェクト作成
6. **保存**: .ptファイルとして保存

## パフォーマンス注意事項

- エッジ構築処理は計算コストが高いため、大規模メッシュでは時間がかかります
- 進捗はtqdmで表示されます
- メモリ使用量はメッシュサイズに比例します

## エラーハンドリング

- ファイルが見つからない場合
- 必須データが存在しない場合
- メッシュ接続性の問題
- メモリ不足

## 使用例

```python
# 変換実行
converter = VtkToGraphConverter('simulation_result.vtk')
converter.convert_and_save('graph_data.pt')

# 保存されたデータの読み込み
import torch
data = torch.load('graph_data.pt')
print(f"Nodes: {data.x.shape[0]}, Edges: {data.edge_index.shape[1]}")
```

## 拡張性

このベースライン実装は以下の拡張が可能です：

- 物理ベース特徴量の追加
- 複数時系列データの対応
- カスタム特徴量エンジニアリング
- 異なるメッシュタイプの対応