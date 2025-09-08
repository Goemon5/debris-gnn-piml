#!/usr/bin/env python3
"""
processed_dataフォルダの変更を監視してGoogle Driveに自動同期するスクリプト
"""

import os
import time
import logging
from pathlib import Path
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import subprocess
import threading
import queue

# 設定
PROCESSED_DATA_DIR = "/Users/takeuchidaiki/research/debris-gnn-piml/processed_data"
SYNC_QUEUE = queue.Queue()

# ログ設定
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('gdrive_sync.log'),
        logging.StreamHandler()
    ]
)

class ProcessedDataHandler(FileSystemEventHandler):
    """processed_dataフォルダの変更を監視するハンドラー"""
    
    def __init__(self):
        super().__init__()
        self.sync_delay = 5  # 5秒間の遅延後に同期
        
    def on_created(self, event):
        if event.is_directory:
            logging.info(f"新しいフォルダが作成されました: {event.src_path}")
            self.schedule_sync(event.src_path)
    
    def on_modified(self, event):
        if event.is_directory:
            logging.info(f"フォルダが変更されました: {event.src_path}")
            self.schedule_sync(event.src_path)
    
    def schedule_sync(self, path):
        """同期をキューに追加"""
        SYNC_QUEUE.put(path)

def sync_worker():
    """Google Driveへの同期を実行するワーカー"""
    processed_paths = set()
    
    while True:
        try:
            # キューから同期対象パスを取得（タイムアウト付き）
            path = SYNC_QUEUE.get(timeout=1)
            
            # 重複チェック
            if path in processed_paths:
                continue
            processed_paths.add(path)
            
            # 5秒待機（複数の変更をまとめるため）
            time.sleep(5)
            
            # Google Drive CLIを使用して同期
            sync_to_gdrive(path)
            
            # 処理済みパスから削除（メモリ使用量削減）
            processed_paths.discard(path)
            
        except queue.Empty:
            # タイムアウト時は処理済みパスをクリア
            processed_paths.clear()
            continue
        except Exception as e:
            logging.error(f"同期エラー: {e}")

def sync_to_gdrive(local_path):
    """Google Driveに同期する"""
    try:
        # ローカルパスから相対パスを取得
        rel_path = os.path.relpath(local_path, PROCESSED_DATA_DIR)
        
        # Google Drive上のパス
        gdrive_path = f"debris-gnn-piml/processed_data/{rel_path}"
        
        logging.info(f"Google Driveに同期開始: {local_path} -> {gdrive_path}")
        
        # gdrive コマンドを使用（インストールが必要）
        # 代替案: rclone, google-drive-ocamlfuseなども利用可能
        if check_gdrive_cli():
            sync_with_gdrive_cli(local_path, gdrive_path)
        elif check_rclone():
            sync_with_rclone(local_path, rel_path)
        else:
            logging.error("Google Drive同期ツールが見つかりません。gdrive CLI または rclone をインストールしてください。")
            
    except Exception as e:
        logging.error(f"同期処理でエラー: {e}")

def check_gdrive_cli():
    """gdrive CLIの存在確認"""
    try:
        result = subprocess.run(['gdrive', 'version'], capture_output=True, text=True)
        return result.returncode == 0
    except FileNotFoundError:
        return False

def check_rclone():
    """rcloneの存在確認"""
    try:
        result = subprocess.run(['rclone', 'version'], capture_output=True, text=True)
        return result.returncode == 0
    except FileNotFoundError:
        return False

def sync_with_gdrive_cli(local_path, gdrive_path):
    """gdrive CLIを使用した同期"""
    try:
        # フォルダの場合は再帰的にアップロード
        if os.path.isdir(local_path):
            cmd = ['gdrive', 'upload', '--recursive', '--parent', 'your_folder_id', local_path]
        else:
            cmd = ['gdrive', 'upload', '--parent', 'your_folder_id', local_path]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            logging.info(f"同期成功: {local_path}")
        else:
            logging.error(f"同期失敗: {result.stderr}")
            
    except Exception as e:
        logging.error(f"gdrive CLI同期エラー: {e}")

def sync_with_rclone(local_path, rel_path):
    """rcloneを使用した同期"""
    try:
        # rcloneの設定名を 'gdrive' と仮定
        remote_path = f"gdrive:debris-gnn-piml/processed_data/{rel_path}"
        
        if os.path.isdir(local_path):
            cmd = ['rclone', 'sync', local_path, remote_path, '-v']
        else:
            cmd = ['rclone', 'copy', local_path, os.path.dirname(remote_path), '-v']
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            logging.info(f"rclone同期成功: {local_path}")
        else:
            logging.error(f"rclone同期失敗: {result.stderr}")
            
    except Exception as e:
        logging.error(f"rclone同期エラー: {e}")

def main():
    """メイン関数"""
    # processed_dataフォルダの存在確認
    if not os.path.exists(PROCESSED_DATA_DIR):
        logging.error(f"監視対象フォルダが存在しません: {PROCESSED_DATA_DIR}")
        return
    
    logging.info(f"processed_dataフォルダの監視を開始: {PROCESSED_DATA_DIR}")
    
    # 同期ワーカーをバックグラウンドで開始
    sync_thread = threading.Thread(target=sync_worker, daemon=True)
    sync_thread.start()
    
    # ファイルシステム監視の設定
    event_handler = ProcessedDataHandler()
    observer = Observer()
    observer.schedule(event_handler, PROCESSED_DATA_DIR, recursive=True)
    
    # 監視開始
    observer.start()
    logging.info("フォルダ監視が開始されました。Ctrl+Cで終了します。")
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logging.info("監視を終了しています...")
        observer.stop()
    
    observer.join()
    logging.info("監視が終了しました。")

if __name__ == "__main__":
    main()