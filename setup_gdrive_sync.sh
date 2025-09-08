#!/bin/bash

# Google Drive同期環境のセットアップスクリプト

echo "=== Google Drive同期環境セットアップ ==="

# 必要なPythonパッケージのインストール
echo "Pythonパッケージをインストール中..."
pip3 install watchdog

# Google Drive CLIツールの選択肢を表示
echo ""
echo "Google Drive同期ツールの選択:"
echo "1. gdrive CLI (推奨)"
echo "2. rclone"
echo "3. 両方インストール"
read -p "選択してください (1-3): " choice

case $choice in
    1)
        echo "gdrive CLIをインストール中..."
        install_gdrive_cli
        ;;
    2)
        echo "rcloneをインストール中..."
        install_rclone
        ;;
    3)
        echo "両方のツールをインストール中..."
        install_gdrive_cli
        install_rclone
        ;;
    *)
        echo "無効な選択です。"
        exit 1
        ;;
esac

# 権限設定
chmod +x sync_to_gdrive.py

echo ""
echo "=== セットアップ完了 ==="
echo "次の手順:"
echo "1. Google Drive認証を完了してください"
echo "2. python3 sync_to_gdrive.py で監視を開始"
echo ""

function install_gdrive_cli() {
    if command -v gdrive &> /dev/null; then
        echo "gdrive CLIは既にインストールされています"
        return
    fi
    
    # macOSの場合
    if [[ "$OSTYPE" == "darwin"* ]]; then
        if command -v brew &> /dev/null; then
            echo "Homebrewでgdrive CLIをインストール中..."
            brew install gdrive
        else
            echo "Homebrewが見つかりません。手動でgdrive CLIをインストールしてください。"
            echo "https://github.com/prasmussen/gdrive"
        fi
    # Linuxの場合
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        echo "gdrive CLIを手動ダウンロード中..."
        wget -O gdrive https://github.com/prasmussen/gdrive/releases/download/2.1.1/gdrive_2.1.1_linux_386.tar.gz
        tar -xf gdrive_2.1.1_linux_386.tar.gz
        sudo mv gdrive /usr/local/bin/
        sudo chmod +x /usr/local/bin/gdrive
        rm gdrive_2.1.1_linux_386.tar.gz
    else
        echo "サポートされていないOSです。手動でgdrive CLIをインストールしてください。"
    fi
}

function install_rclone() {
    if command -v rclone &> /dev/null; then
        echo "rcloneは既にインストールされています"
        return
    fi
    
    echo "rcloneをインストール中..."
    curl https://rclone.org/install.sh | sudo bash
    
    echo "rcloneの設定を開始します..."
    echo "以下のコマンドでGoogle Driveを設定してください:"
    echo "rclone config"
    echo "リモート名は 'gdrive' にしてください"
}