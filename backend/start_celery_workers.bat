@echo off
REM Celery Worker启动脚本 (Windows)

echo 启动Celery Workers...

REM 创建日志目录
if not exist logs mkdir logs

REM 视频分析Worker
start "Video Worker" celery -A app.services.celery_app worker -Q video_analysis,realtime_analysis -c 2 --max-tasks-per-child=10 -n video_worker@%%h --loglevel=info --logfile=logs/celery_video_worker.log

REM 通知Worker
start "Notification Worker" celery -A app.services.celery_app worker -Q notifications -c 10 --max-tasks-per-child=100 -n notification_worker@%%h --loglevel=info --logfile=logs/celery_notification_worker.log

REM 报表和维护Worker
start "Report Worker" celery -A app.services.celery_app worker -Q reports,maintenance -c 4 --max-tasks-per-child=50 -n report_worker@%%h --loglevel=info --logfile=logs/celery_report_worker.log

REM Celery Beat（定时任务）
start "Celery Beat" celery -A app.services.celery_app beat --loglevel=info --logfile=logs/celery_beat.log

REM Flower（任务监控）
start "Flower" celery -A app.services.celery_app flower --port=5555 --loglevel=info

echo Celery Workers启动完成
echo Flower监控: http://localhost:5555
pause
