#!/bin/bash
# Celery Worker启动脚本

# 视频分析Worker（GPU加速，2个并发）
celery -A app.services.celery_app worker \
  -Q video_analysis,realtime_analysis \
  -c 2 \
  --max-tasks-per-child=10 \
  -n video_worker@%h \
  --loglevel=info \
  --logfile=logs/celery_video_worker.log &

# 通知Worker（高并发，10个并发）
celery -A app.services.celery_app worker \
  -Q notifications \
  -c 10 \
  --max-tasks-per-child=100 \
  -n notification_worker@%h \
  --loglevel=info \
  --logfile=logs/celery_notification_worker.log &

# 报表和维护Worker（4个并发）
celery -A app.services.celery_app worker \
  -Q reports,maintenance \
  -c 4 \
  --max-tasks-per-child=50 \
  -n report_worker@%h \
  --loglevel=info \
  --logfile=logs/celery_report_worker.log &

# Celery Beat（定时任务调度器）
celery -A app.services.celery_app beat \
  --loglevel=info \
  --logfile=logs/celery_beat.log &

# Flower（任务监控，可选）
celery -A app.services.celery_app flower \
  --port=5555 \
  --loglevel=info &

echo "Celery Workers启动完成"
echo "Flower监控: http://localhost:5555"
