#!/bin/bash

# ===================================================================
# OpenFOAM全ケースデータ処理スクリプト
# 90個のシミュレーションケースを一括処理し、GNN学習用データに変換
# ===================================================================

# 設定変数
SIMULATION_BASE_DIR="./simulation_results_90cases"  # シミュレーションデータのベースディレクトリ
OUTPUT_BASE_DIR="./processed_data"  # 出力先のベースディレクトリ
PYTHON_SCRIPT="process_data.py"  # データ処理用Pythonスクリプト
LOG_DIR="./logs"  # ログファイルディレクトリ
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
MAIN_LOG="${LOG_DIR}/process_all_${TIMESTAMP}.log"

# 並列処理設定
MAX_PARALLEL_JOBS=4  # 同時実行ジョブ数（メモリ使用量に応じて調整）

# カラー出力
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# ===================================================================
# 関数定義
# ===================================================================

# エラー出力関数
error() {
    echo -e "${RED}[ERROR]${NC} $1" | tee -a "$MAIN_LOG"
}

# 警告出力関数
warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1" | tee -a "$MAIN_LOG"
}

# 情報出力関数
info() {
    echo -e "${BLUE}[INFO]${NC} $1" | tee -a "$MAIN_LOG"
}

# 成功出力関数
success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1" | tee -a "$MAIN_LOG"
}

# 前提条件チェック
check_prerequisites() {
    info "Checking prerequisites..."
    
    # Python スクリプトの存在確認
    if [ ! -f "$PYTHON_SCRIPT" ]; then
        error "Python script not found: $PYTHON_SCRIPT"
        exit 1
    fi
    
    # Python環境確認
    if ! command -v python3 &> /dev/null; then
        error "Python3 is not installed"
        exit 1
    fi
    
    # 必要なPythonパッケージの確認
    python3 -c "import numpy, pyvista" 2>/dev/null
    if [ $? -ne 0 ]; then
        error "Required Python packages (numpy, pyvista) are not installed"
        echo "Install with: pip install numpy pyvista"
        exit 1
    fi
    
    # シミュレーションディレクトリの確認
    if [ ! -d "$SIMULATION_BASE_DIR" ]; then
        warning "Simulation directory not found: $SIMULATION_BASE_DIR"
        warning "Creating example directory structure..."
        mkdir -p "$SIMULATION_BASE_DIR"
    fi
    
    # 出力ディレクトリの作成
    mkdir -p "$OUTPUT_BASE_DIR"
    mkdir -p "$LOG_DIR"
    
    success "Prerequisites check completed"
}

# ケースディレクトリの検索
find_cases() {
    info "Searching for simulation cases..."
    
    CASE_DIRS=()
    
    # 実際のディレクトリ構造（pattern_XX_YYY形式）をスキャン
    if [ -d "$SIMULATION_BASE_DIR" ]; then
        for case_dir in "$SIMULATION_BASE_DIR"/*; do
            if [ -d "$case_dir" ] && [[ "$(basename "$case_dir")" =~ ^pattern_[0-9]+_(center|side|upwind)$ ]]; then
                # constant/polyMeshディレクトリが存在するかチェック
                if [ -d "$case_dir/constant/polyMesh" ]; then
                    CASE_DIRS+=("$case_dir")
                fi
            fi
        done
    fi
    
    # pattern_XX copy などの不正なディレクトリを除外
    local filtered_dirs=()
    for case_dir in "${CASE_DIRS[@]}"; do
        case_name=$(basename "$case_dir")
        if [[ ! "$case_name" =~ "copy" ]]; then
            filtered_dirs+=("$case_dir")
        fi
    done
    CASE_DIRS=("${filtered_dirs[@]}")
    
    # 重複を削除
    CASE_DIRS=($(printf "%s\n" "${CASE_DIRS[@]}" | sort -u))
    
    if [ ${#CASE_DIRS[@]} -eq 0 ]; then
        error "No simulation cases found in $SIMULATION_BASE_DIR"
        info "Looking for directories with pattern: pattern_XX_YYY where YYY is center/side/upwind"
        exit 1
    fi
    
    success "Found ${#CASE_DIRS[@]} simulation cases"
    
    # 最初の10ケースを表示（確認用）
    info "Sample cases found:"
    for i in "${!CASE_DIRS[@]}"; do
        if [ $i -lt 10 ]; then
            info "  $(basename "${CASE_DIRS[$i]}")"
        fi
    done
    if [ ${#CASE_DIRS[@]} -gt 10 ]; then
        info "  ... and $((${#CASE_DIRS[@]} - 10)) more cases"
    fi
}

# 単一ケースの処理
process_single_case() {
    local case_dir=$1
    local case_name=$(basename "$case_dir")
    local output_dir="${OUTPUT_BASE_DIR}/${case_name}"
    local log_file="${LOG_DIR}/${case_name}_${TIMESTAMP}.log"
    
    info "Processing: $case_name"
    
    # Pythonスクリプト実行
    python3 "$PYTHON_SCRIPT" "$case_dir" --output "$OUTPUT_BASE_DIR" --verbose > "$log_file" 2>&1
    
    if [ $? -eq 0 ]; then
        # 出力ファイルの確認
        if [ -f "${output_dir}/nodes.npy" ] && \
           [ -f "${output_dir}/edges.npy" ] && \
           [ -f "${output_dir}/velocity_field.npy" ] && \
           [ -f "${output_dir}/pressure_field.npy" ] && \
           [ -f "${output_dir}/concentration_target.npy" ]; then
            success "Completed: $case_name"
            return 0
        else
            error "Missing output files for: $case_name"
            return 1
        fi
    else
        error "Failed: $case_name (check log: $log_file)"
        return 1
    fi
}

# 並列処理実行
process_cases_parallel() {
    info "Starting parallel processing (max $MAX_PARALLEL_JOBS jobs)..."
    
    local total_cases=${#CASE_DIRS[@]}
    local completed=0
    local failed=0
    local pids=()
    local case_idx=0
    
    # プログレスバー表示関数
    show_progress() {
        local current=$1
        local total=$2
        local percent=$((current * 100 / total))
        local bar_length=50
        local filled_length=$((percent * bar_length / 100))
        
        printf "\rProgress: ["
        printf "%${filled_length}s" | tr ' ' '='
        printf "%$((bar_length - filled_length))s" | tr ' ' ' '
        printf "] %d%% (%d/%d)" "$percent" "$current" "$total"
    }
    
    # ケースの処理
    while [ $case_idx -lt $total_cases ] || [ ${#pids[@]} -gt 0 ]; do
        # 新しいジョブを開始
        while [ ${#pids[@]} -lt $MAX_PARALLEL_JOBS ] && [ $case_idx -lt $total_cases ]; do
            case_dir="${CASE_DIRS[$case_idx]}"
            process_single_case "$case_dir" &
            pids+=($!)
            ((case_idx++))
        done
        
        # 完了したジョブをチェック
        local new_pids=()
        for pid in "${pids[@]}"; do
            if kill -0 "$pid" 2>/dev/null; then
                new_pids+=($pid)
            else
                wait "$pid"
                if [ $? -eq 0 ]; then
                    ((completed++))
                else
                    ((failed++))
                fi
                show_progress $((completed + failed)) $total_cases
            fi
        done
        pids=("${new_pids[@]}")
        
        # 短い待機
        sleep 0.5
    done
    
    echo ""  # プログレスバーの後の改行
    
    success "Processing completed: $completed succeeded, $failed failed out of $total_cases cases"
    
    return $failed
}

# 処理結果のサマリー
generate_summary() {
    info "Generating processing summary..."
    
    local summary_file="${LOG_DIR}/summary_${TIMESTAMP}.txt"
    
    {
        echo "====================================="
        echo "Data Processing Summary"
        echo "====================================="
        echo "Timestamp: $(date)"
        echo "Total cases found: ${#CASE_DIRS[@]}"
        echo ""
        echo "Output directory: $OUTPUT_BASE_DIR"
        echo ""
        echo "Processed cases:"
        echo "-------------------------------------"
        
        for case_dir in "${CASE_DIRS[@]}"; do
            case_name=$(basename "$case_dir")
            output_dir="${OUTPUT_BASE_DIR}/${case_name}"
            
            if [ -d "$output_dir" ]; then
                echo "✓ $case_name"
                if [ -f "${output_dir}/nodes.npy" ]; then
                    local nodes_size=$(du -h "${output_dir}/nodes.npy" | cut -f1)
                    echo "  - nodes.npy: $nodes_size"
                fi
                if [ -f "${output_dir}/edges.npy" ]; then
                    local edges_size=$(du -h "${output_dir}/edges.npy" | cut -f1)
                    echo "  - edges.npy: $edges_size"
                fi
            else
                echo "✗ $case_name - No output"
            fi
        done
        
        echo ""
        echo "====================================="
        echo "Total disk usage: $(du -sh "$OUTPUT_BASE_DIR" 2>/dev/null | cut -f1)"
        echo "====================================="
    } > "$summary_file"
    
    cat "$summary_file"
    info "Summary saved to: $summary_file"
}

# データ検証
validate_data() {
    info "Validating processed data..."
    
    local validation_script=$(cat << 'EOF'
import numpy as np
import sys
from pathlib import Path

def validate_case(case_dir):
    """単一ケースのデータ検証"""
    case_path = Path(case_dir)
    required_files = ['nodes.npy', 'edges.npy', 'velocity_field.npy', 
                     'pressure_field.npy', 'concentration_target.npy']
    
    errors = []
    for file_name in required_files:
        file_path = case_path / file_name
        if not file_path.exists():
            errors.append(f"Missing: {file_name}")
        else:
            try:
                data = np.load(file_path)
                if data.size == 0:
                    errors.append(f"Empty: {file_name}")
                elif file_name == 'nodes.npy' and data.shape[1] != 5:
                    errors.append(f"Invalid shape for nodes: {data.shape}")
                elif file_name == 'edges.npy' and data.shape[0] != 2:
                    errors.append(f"Invalid shape for edges: {data.shape}")
            except Exception as e:
                errors.append(f"Error loading {file_name}: {e}")
    
    return errors

if __name__ == "__main__":
    output_dir = sys.argv[1]
    total_errors = 0
    
    for case_dir in Path(output_dir).iterdir():
        if case_dir.is_dir():
            errors = validate_case(case_dir)
            if errors:
                print(f"✗ {case_dir.name}:")
                for error in errors:
                    print(f"  - {error}")
                total_errors += 1
            else:
                print(f"✓ {case_dir.name}: Valid")
    
    if total_errors == 0:
        print("\nAll cases validated successfully!")
        sys.exit(0)
    else:
        print(f"\nValidation failed for {total_errors} cases")
        sys.exit(1)
EOF
)
    
    echo "$validation_script" | python3 - "$OUTPUT_BASE_DIR"
    
    if [ $? -eq 0 ]; then
        success "Data validation passed"
    else
        warning "Data validation found issues"
    fi
}

# クリーンアップ
cleanup() {
    info "Cleaning up temporary files..."
    # 必要に応じて一時ファイルの削除
    success "Cleanup completed"
}

# ===================================================================
# メイン処理
# ===================================================================

main() {
    echo "====================================="
    echo "OpenFOAM Data Processing Pipeline"
    echo "====================================="
    echo "Start time: $(date)"
    echo ""
    
    # 前提条件チェック
    check_prerequisites
    
    # ケースディレクトリの検索
    find_cases
    
    # 処理実行の確認
    echo ""
    read -p "Process ${#CASE_DIRS[@]} cases? (y/n): " -n 1 -r
    echo ""
    
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        warning "Processing cancelled by user"
        exit 0
    fi
    
    # データ処理実行
    process_cases_parallel
    failed_count=$?
    
    # サマリー生成
    generate_summary
    
    # データ検証
    validate_data
    
    # クリーンアップ
    cleanup
    
    echo ""
    echo "====================================="
    echo "Processing Complete"
    echo "End time: $(date)"
    echo "Logs saved to: $LOG_DIR"
    echo "====================================="
    
    exit $failed_count
}

# スクリプト実行
main "$@"