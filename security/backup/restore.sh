#!/bin/bash
"""
灾难恢复脚本
用于从备份恢复数据库和视频文件
"""

set -e

# 显示使用说明
usage() {
    echo "使用方法: $0 [选项]"
    echo ""
    echo "选项:"
    echo "  -t, --type TYPE        恢复类型: database 或 videos"
    echo "  -f, --file FILE        备份文件路径"
    echo "  -d, --destination DIR  恢复目标目录（仅用于视频恢复）"
    echo "  -h, --help             显示此帮助信息"
    echo ""
    echo "示例:"
    echo "  $0 --type database --file /var/backups/forklift/db_backup_20260303.sql.gz"
    echo "  $0 --type videos --file /var/backups/videos/videos_backup_20260303.tar.gz --destination /var/data/videos"
    exit 1
}

# 解析参数
RESTORE_TYPE=""
BACKUP_FILE=""
DESTINATION=""

while [[ $# -gt 0 ]]; do
    case $1 in
        -t|--type)
            RESTORE_TYPE="$2"
            shift 2
            ;;
        -f|--file)
            BACKUP_FILE="$2"
            shift 2
            ;;
        -d|--destination)
            DESTINATION="$2"
            shift 2
            ;;
        -h|--help)
            usage
            ;;
        *)
            echo "错误: 未知选项 $1"
            usage
            ;;
    esac
done

# 验证参数
if [ -z "$RESTORE_TYPE" ] || [ -z "$BACKUP_FILE" ]; then
    echo "错误: 必须指定恢复类型和备份文件"
    usage
fi

if [ ! -f "$BACKUP_FILE" ]; then
    echo "错误: 备份文件不存在: $BACKUP_FILE"
    exit 1
fi

# 数据库配置
DB_TYPE="${DB_TYPE:-postgresql}"
DB_HOST="${DB_HOST:-localhost}"
DB_PORT="${DB_PORT:-5432}"
DB_NAME="${DB_NAME:-forklift_db}"
DB_USER="${DB_USER:-postgres}"
DB_PASSWORD="${DB_PASSWORD}"

echo "========================================="
echo "灾难恢复工具"
echo "========================================="
echo "恢复类型: $RESTORE_TYPE"
echo "备份文件: $BACKUP_FILE"
echo "开始时间: $(date)"
echo "========================================="

# 确认操作
read -p "警告: 此操作将覆盖现有数据。是否继续? (yes/no): " CONFIRM
if [ "$CONFIRM" != "yes" ]; then
    echo "操作已取消"
    exit 0
fi

# 执行恢复
if [ "$RESTORE_TYPE" = "database" ]; then
    echo "开始恢复数据库..."

    if [ "$DB_TYPE" = "postgresql" ]; then
        echo "使用PostgreSQL恢复..."

        # 解压并恢复
        gunzip -c "$BACKUP_FILE" | PGPASSWORD="$DB_PASSWORD" psql \
            -h "$DB_HOST" \
            -p "$DB_PORT" \
            -U "$DB_USER" \
            -d "$DB_NAME"

    elif [ "$DB_TYPE" = "mysql" ]; then
        echo "使用MySQL恢复..."

        # 解压并恢复
        gunzip -c "$BACKUP_FILE" | mysql \
            -h "$DB_HOST" \
            -P "$DB_PORT" \
            -u "$DB_USER" \
            -p"$DB_PASSWORD" \
            "$DB_NAME"
    else
        echo "错误: 不支持的数据库类型: $DB_TYPE"
        exit 1
    fi

    if [ $? -eq 0 ]; then
        echo "数据库恢复成功"
    else
        echo "错误: 数据库恢复失败"
        exit 1
    fi

elif [ "$RESTORE_TYPE" = "videos" ]; then
    if [ -z "$DESTINATION" ]; then
        echo "错误: 视频恢复需要指定目标目录 (-d)"
        exit 1
    fi

    echo "开始恢复视频文件..."
    echo "目标目录: $DESTINATION"

    # 创建目标目录
    mkdir -p "$DESTINATION"

    # 解压恢复
    tar --extract \
        --gzip \
        --file="$BACKUP_FILE" \
        --directory="$(dirname $DESTINATION)"

    if [ $? -eq 0 ]; then
        FILE_COUNT=$(find "$DESTINATION" -type f | wc -l)
        echo "视频文件恢复成功"
        echo "恢复文件数量: $FILE_COUNT"
    else
        echo "错误: 视频文件恢复失败"
        exit 1
    fi

else
    echo "错误: 不支持的恢复类型: $RESTORE_TYPE"
    echo "支持的类型: database, videos"
    exit 1
fi

echo "========================================="
echo "恢复完成"
echo "完成时间: $(date)"
echo "========================================="
