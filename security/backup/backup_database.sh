#!/bin/bash
"""
数据库备份脚本
支持PostgreSQL和MySQL数据库的自动备份
"""

set -e

# 配置
BACKUP_DIR="${BACKUP_DIR:-/var/backups/forklift}"
RETENTION_DAYS="${RETENTION_DAYS:-30}"
DB_TYPE="${DB_TYPE:-postgresql}"
DB_HOST="${DB_HOST:-localhost}"
DB_PORT="${DB_PORT:-5432}"
DB_NAME="${DB_NAME:-forklift_db}"
DB_USER="${DB_USER:-postgres}"
DB_PASSWORD="${DB_PASSWORD}"

# 创建备份目录
mkdir -p "$BACKUP_DIR"

# 生成备份文件名
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
BACKUP_FILE="$BACKUP_DIR/db_backup_$TIMESTAMP.sql.gz"

echo "开始备份数据库: $DB_NAME"
echo "备份时间: $(date)"

# 根据数据库类型执行备份
if [ "$DB_TYPE" = "postgresql" ]; then
    echo "使用PostgreSQL备份..."
    PGPASSWORD="$DB_PASSWORD" pg_dump \
        -h "$DB_HOST" \
        -p "$DB_PORT" \
        -U "$DB_USER" \
        -d "$DB_NAME" \
        --format=plain \
        --no-owner \
        --no-acl | gzip > "$BACKUP_FILE"

elif [ "$DB_TYPE" = "mysql" ]; then
    echo "使用MySQL备份..."
    mysqldump \
        -h "$DB_HOST" \
        -P "$DB_PORT" \
        -u "$DB_USER" \
        -p"$DB_PASSWORD" \
        --single-transaction \
        --routines \
        --triggers \
        "$DB_NAME" | gzip > "$BACKUP_FILE"
else
    echo "错误: 不支持的数据库类型: $DB_TYPE"
    exit 1
fi

# 检查备份是否成功
if [ $? -eq 0 ]; then
    BACKUP_SIZE=$(du -h "$BACKUP_FILE" | cut -f1)
    echo "备份成功: $BACKUP_FILE (大小: $BACKUP_SIZE)"

    # 可选：上传到云存储
    if [ -n "$S3_BUCKET" ]; then
        echo "上传备份到S3..."
        aws s3 cp "$BACKUP_FILE" "s3://$S3_BUCKET/backups/"
        echo "S3上传完成"
    fi

    # 清理旧备份
    echo "清理超过 $RETENTION_DAYS 天的旧备份..."
    find "$BACKUP_DIR" -name "db_backup_*.sql.gz" -mtime +$RETENTION_DAYS -delete

    echo "备份流程完成"
else
    echo "错误: 备份失败"
    exit 1
fi
