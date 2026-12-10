"""备份工具模块"""

# 备份脚本说明
#
# 1. backup_database.sh - 数据库备份
#    环境变量:
#      - BACKUP_DIR: 备份目录 (默认: /var/backups/forklift)
#      - RETENTION_DAYS: 保留天数 (默认: 30)
#      - DB_TYPE: 数据库类型 (postgresql/mysql)
#      - DB_HOST: 数据库主机
#      - DB_PORT: 数据库端口
#      - DB_NAME: 数据库名称
#      - DB_USER: 数据库用户
#      - DB_PASSWORD: 数据库密码
#      - S3_BUCKET: S3存储桶 (可选)
#
# 2. backup_videos.sh - 视频文件备份
#    环境变量:
#      - VIDEO_DIR: 视频目录 (默认: /var/data/videos)
#      - BACKUP_DIR: 备份目录 (默认: /var/backups/videos)
#      - RETENTION_DAYS: 保留天数 (默认: 90)
#      - INCREMENTAL: 是否增量备份 (true/false)
#      - S3_BUCKET: S3存储桶 (可选)
#
# 3. restore.sh - 灾难恢复
#    用法:
#      ./restore.sh --type database --file /path/to/backup.sql.gz
#      ./restore.sh --type videos --file /path/to/backup.tar.gz --destination /var/data/videos

__all__ = []
