#!/usr/bin/env python3
"""
CFD結果の簡単な分析スクリプト
"""

import numpy as np
import re

def extract_numbers_from_openfoam(filepath):
    """OpenFOAMファイルから数値データを抽出"""
    try:
        with open(filepath, 'r') as f:
            content = f.read()
        
        # internalFieldから数値のリストを抽出
        # List<scalar>の後の数字（データサイズ）を取得
        size_match = re.search(r'List<scalar>\s*(\d+)', content)
        if not size_match:
            print(f"List<scalar>が見つかりません: {filepath}")
            return None
        
        expected_size = int(size_match.group(1))
        print(f"期待されるデータサイズ: {expected_size}")
        
        # 括弧で囲まれたデータ部分を抽出
        paren_start = content.find('(', size_match.end())
        paren_end = content.rfind(')')
        
        if paren_start == -1 or paren_end == -1:
            print("括弧で囲まれたデータが見つかりません")
            return None
        
        data_section = content[paren_start+1:paren_end]
        
        # 改行で分割して数値を抽出
        lines = data_section.split('\n')
        values = []
        
        for line in lines:
            line = line.strip()
            if line and not line.startswith('//'):
                # 各行から数値を抽出
                numbers = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', line)
                for num_str in numbers:
                    try:
                        values.append(float(num_str))
                    except ValueError:
                        pass
        
        print(f"実際に抽出されたデータサイズ: {len(values)}")
        
        if len(values) > 0:
            return np.array(values[:expected_size])
        else:
            return None
            
    except Exception as e:
        print(f"エラー: {e}")
        return None

def analyze_case_simple(case_name, filepath):
    """単一ケースの簡単な分析"""
    print(f"\n=== {case_name} ===")
    
    data = extract_numbers_from_openfoam(filepath)
    
    if data is not None:
        print(f"データ形状: {data.shape}")
        print(f"統計:")
        print(f"  最小値: {np.min(data):.6f}")
        print(f"  最大値: {np.max(data):.6f}")
        print(f"  平均値: {np.mean(data):.6f}")
        print(f"  標準偏差: {np.std(data):.6f}")
        
        # 一意な値の数を確認
        unique_values = np.unique(data)
        print(f"  一意な値の数: {len(unique_values)}")
        print(f"  一意な値（最初の10個）: {unique_values[:10]}")
        
        if len(unique_values) == 1:
            print("  ⚠️ 警告: すべてのセルが同じ値です！")
        
        # 各値の出現回数
        value_counts = {}
        for val in unique_values[:5]:  # 最初の5つの値
            count = np.sum(data == val)
            percentage = count / len(data) * 100
            value_counts[val] = (count, percentage)
            print(f"  値 {val:.3f}: {count}セル ({percentage:.2f}%)")
        
        return {
            'shape': data.shape,
            'min': float(np.min(data)),
            'max': float(np.max(data)),
            'mean': float(np.mean(data)),
            'std': float(np.std(data)),
            'unique_values': len(unique_values),
            'all_same': len(unique_values) == 1
        }
    else:
        print("データの読み込みに失敗")
        return None

if __name__ == "__main__":
    print("CFD匂い拡散シミュレーション結果の簡単分析")
    print("=" * 50)
    
    # 各ケースの2.5秒時点のTフィールドを分析
    cases = [
        ("pattern_01_center", "/Users/takeuchidaiki/research/debris-gnn-piml/test_odor_results/pattern_01_center/2.5/T"),
        ("pattern_01_side", "/Users/takeuchidaiki/research/debris-gnn-piml/test_odor_results/pattern_01_side/2.5/T"),
        ("pattern_01_upwind", "/Users/takeuchidaiki/research/debris-gnn-piml/test_odor_results/pattern_01_upwind/2.5/T")
    ]
    
    results = []
    for case_name, filepath in cases:
        result = analyze_case_simple(case_name, filepath)
        if result:
            results.append((case_name, result))
    
    print("\n" + "=" * 50)
    print("分析サマリー")
    print("=" * 50)
    
    all_same_count = 0
    for case_name, result in results:
        if result['all_same']:
            all_same_count += 1
            print(f"❌ {case_name}: すべて同じ値 ({result['mean']:.3f})")
        else:
            print(f"✅ {case_name}: 正常な分布")
    
    if all_same_count > 0:
        print(f"\n🚨 重大な問題: {all_same_count}/{len(results)} ケースで濃度が一定値になっています")
        print("これは物理的に不自然で、シミュレーション設定に問題がある可能性があります")
    else:
        print("\n✅ すべてのケースで正常な濃度分布が確認できました")