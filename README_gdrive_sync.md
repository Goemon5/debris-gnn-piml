# Google Drive自動同期設定

`processed_data` フォルダに新しいフォルダが追加されると自動的にGoogle Driveに同期するシステムです。

## セットアップ手順

### 1. 環境構築
```bash
./setup_gdrive_sync.sh
```

### 2. Google Drive認証

#### gdrive CLIの場合:
```bash
gdrive about
# ブラウザで認証を完了
```

#### rcloneの場合:
```bash
rclone config
# Interactive設定でGoogle Driveを設定（リモート名: 'gdrive'）
```

### 3. 監視開始
```bash
python3 sync_to_gdrive.py
```

## 機能説明

- **リアルタイム監視**: `processed_data` フォルダの変更を即座に検知
- **自動同期**: 新しいフォルダや変更されたフォルダをGoogle Driveに同期
- **重複回避**: 同じフォルダの複数回同期を防止
- **ログ記録**: `gdrive_sync.log` に同期履歴を保存

## サポートツール

- **gdrive CLI** (推奨): 軽量で高速
- **rclone**: 多機能で詳細な設定が可能

## トラブルシューティング

### 認証エラー
```bash
# gdrive CLI
gdrive about

# rclone
rclone config reconnect gdrive:
```

### 権限エラー
```bash
chmod +x sync_to_gdrive.py
```

### ログ確認
```bash
tail -f gdrive_sync.log
```

## 停止方法
監視プロセス中に `Ctrl+C` で安全に停止できます。