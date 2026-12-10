#!/bin/bash
"""
视频文件备份脚本
支持增量备份和云存储同步
"""

set -e

# 配置
VIDEO_DIR="${VIDEO_DIR:-/var/data/videos}"
BACKUP_DIR="${BACKUP_DIR:-/var/backups/videos}"
RETENTION_DAYS="${RETENTION_DAYS:-90}"
INCREMENTAL="${INCREMENTAL:-true}"

# 创建备份目录
mkdir -p "$BACKUP_DIR"

# 生成备份文件名
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
BACKUP_FILE="$BACKUP_DIR/videos_backup_$TIMESTAMP.tar.gz"

echo "开始备份视频文件"
echo "源目录: $VIDEO_DIR"
echo "备份时间: $(date)"

# 检查源目录是否存在
if [ ! -d "$VIDEO_DIR" ]; then
    echo "错误: 视频目录不存在: $VIDEO_DIR"
    exit 1
fi

# 执行备份
if [ "$INCREMENTAL" = "true" ]; then
    # 增量备份
    SNAPSHOT_FILE="$BACKUP_DIR/snapshot.snar"
    echo "执行增量备份..."

    tar --create \
        --gzip \
        --file="$BACKUP_FILE" \
        --listed-incremental="$SNAPSHOT_FILE" \
        --directory="$(dirname $VIDEO_DIR)" \
        "$(basename $VIDEO_DIR)"
else
    # 完全备份
    echo "执行完全备份..."

    tar --create \
        --gzip \
        --file="$BACKUP_FILE" \
        --directory="$(dirname $VIDEO_DIR)" \
     asename $VIDEO_DIR)"
fi

# 检查备份是否成功
if [ $? -eq 0 ]; then
    BACKUP_SIZE=$(du -h "$BACKUP_FILE" | cut -f1)
    FILE_COUNT=$(tar -tzf "$BACKUP_FILE" | wc -l)
    echo "备份成功: $BACKUP_FILE"
    echo "备份大小: $BACKUP_SIZE"
    echo "文件数量: $FILE_COUNT"

    # 可选：上传到云存储
    if [ -n "$S3_BUCKET" ]; then
        echo "上传备份到S3..."
        aws s3 cp "$BACKUP_FILE" "s3://$S3_BUCKET/video-backups/" \
            --storage-class GLACIER
        echo "S3上传完成（使用Glacier存储类）"
    fi

    # 清理旧备份
    echo "清理超过 $RETENTION_DAYS 天的旧备份..."
    find "$BACKUP_DIR" -name "videos_backup_*.tar.gz" -mtime +$RETENTION_DAYS -delete

    echo "备份流程完成"
else
    echo "错误: 备份失败"
    exit 1
fi
