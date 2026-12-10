"""
边缘-云端数据同步服务
支持断点续传、网络自适应、优先级队列
"""

import os
import time
import json
import queue
import threading
import requests
from pathlib import Path
from typing import Dict, List, Optional, Callable
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class SyncPriority(Enum):
    """同步优先级"""
    CRITICAL = 1  # 碰撞事件
    HIGH = 2      # 近距离警告
    NORMAL = 3    # 常规检测结果
    LOW = 4       # 统计数据


class NetworkStatus(Enum):
    """网络状态"""
    ONLINE = "online"
    OFFLINE = "offline"
    SLOW = "slow"


class DataSyncService:
    """数据同步服务"""

    def __init__(self, config: Dict, video_cache, metadata_cache):
        """
        初始化数据同步服务

        Args:
            config: 配置字典
            video_cache: 视频缓存管理器
            metadata_cache: 元数据缓存管理器
        """
        self.config = config
        self.video_cache = video_cache
        self.metadata_cache = metadata_cache

        # API配置
        self.api_url = config['cloud']['api_url']
        self.api_key = config['cloud']['api_key']
        self.device_id = config['device']['id']

        # 同步队列（按优先级）
        self.sync_queues = {
            SyncPriority.CRITICAL: queue.PriorityQueue(),
            SyncPriority.HIGH: queue.PriorityQueue(),
            SyncPriority.NORMAL: queue.PriorityQueue(),
            SyncPriority.LOW: queue.PriorityQueue()
        }

        # 网络状态
        self.network_status = NetworkStatus.OFFLINE
        self.last_health_check = 0
        self.health_check_interval = config['network'].get('health_check_interval', 30)

        # 同步统计
        self.stats = {
            'total_synced': 0,
            'total_failed': 0,
            'bytes_uploaded': 0,
            'last_sync_time': None
        }

        # 工作线程
        self.running = True
        self.threads = []
        self._start_workers()

        logger.info("DataSyncService initialized")

    def queue_video_upload(self, segment_id: str, priority: SyncPriority = SyncPriority.NORMAL):
        """将视频片段加入上传队列"""
        metadata = self.video_cache.get_metadata(segment_id)
        if not metadata:
            logger.warning(f"Segment metadata not found: {segment_id}")
            return

        task = {
            'type': 'video',
            'segment_id': segment_id,
            'timestamp': metadata['timestamp'],
            'priority': priority.value
        }

        self.sync_queues[priority].put((priority.value, time.time(), task))
        logger.debug(f"Queued video upload: {segment_id}, priority={priority.name}")

    def queue_metadata_upload(self, data: Dict, priority: SyncPriority = SyncPriority.NORMAL):
        """将元数据加入上传队列"""
        task = {
            'type': 'metadata',
            'data': data,
            'timestamp': time.time(),
            'priority': priority.value
        }

        self.sync_queues[priority].put((priority.value, time.time(), task))
        logger.debug(f"Queued metadata upload: priority={priority.name}")

    def sync_detection_result(self, result: Dict):
        """同步检测结果（实时）"""
        # 根据检测结果确定优先级
        priority = self._determine_priority(result)

        # ��即发送元数据
        self.queue_metadata_upload({
            'device_id': self.device_id,
            'type': 'detection',
            'result': result
        }, priority)

        # 如果是碰撞事件，同时上传视频
        if result.get('collision_detected'):
            segment_id = result.get('segment_id')
            if segment_id:
                self.queue_video_upload(segment_id, SyncPriority.CRITICAL)

    def _determine_priority(self, result: Dict) -> SyncPriority:
        """根据检测结果确定优先级"""
        if result.get('collision_detected'):
            return SyncPriority.CRITICAL
        elif result.get('distance', float('inf')) < 2.0:
            return SyncPriority.HIGH
        else:
            return SyncPriority.NORMAL

    def _start_workers(self):
        """启动工作线程"""
        # 网络健康检查线程
        health_thread = threading.Thread(target=self._health_check_loop, daemon=True)
        health_thread.start()
        self.ths.append(health_thread)

        # 同步工作线程（每个优先级一个）
        for priority in SyncPriority:
            worker = threading.Thread(
                target=self._sync_worker,
                args=(priority,),
                daemon=True
            )
            worker.start()
            self.threads.append(worker)

        # 批量同步线程（处理积压）
        batch_thread = threading.Thread(target=self._batch_sync_loop, daemon=True)
        batch_thread.start()
        self.threads.append(batch_thread)

        logger.info(f"Started {len(self.threads)} worker threads")

    def _health_check_loop(self):
        """网络健康检查循环"""
        wunning:
            try:
                self._check_network_health()
                time.sleep(self.health_check_interval)
            except Exception as e:
                logger.error(f"Health check error: {e}")

    def _check_network_health(self):
        """检查网络健康状态"""
        try:
            start_time = time.time()
            response = requests.get(
                f"{self.api_url}/health",
                timeout=5,
                headers={'X-API-Key': self.api_key}
            )
            latency = time.time() - start_time

            if response.status_code == 200:
                if latency < 1.0:
                    self.network_status = NetworkStatus.ONLINE
                else:
                    self.network_status = NetworkStatus.SLOW
                logger.debug(f"Network health: {self.network_status.value}, latency={latency:.2f}s")
            else:
                self.network_status = NetworkStatus.OFFLINE

        except Exception as e:
            self.network_status = NetworkStatus.OFFLINE
            logger.warning(f"Network health check failed: {e}")

        self.last_health_check = time.time()

    def _sync_worker(self, priority: SyncPriority):
        """同步工作线程"""
        sync_queue = self.sync_queues[priority]

        while self.running:
            try:
                # 等待网络可用
                if self.network_status == NetworkStatus.OFFLINE:
                    time.sleep(5)
                    continue

                # 获取任务（带超时）
                try:
                    _, _, task = sync_queue.get(timeout=1)
                except queue.Empty:
                    continue

                # 执行同步
                success = self._execute_sync_task(task)

                if success:
                    self.stats['total_synced'] += 1
                    self.stats['last_sync_time'] = time.time()
                else:
                    self.stats['total_failed'] += 1

                    # 失败重试（降低优先级）
                    if task.get('retry_count', 0) < 3:
                        task['retry_count'] = task.get('retry_count', 0) + 1
                        time.sleep(2 ** task['retry_count'])  # 指数退避
                        sync_queue.put((priority.value, time.time(), task))

                sync_queue.task_done()

            except Exception as e:
                logger.error(f"Sync worker error ({priority.name}): {e}")

    def _execute_sync_task(self, task: Dict) -> bool:
        """执行同步任务"""
        task_type = task['type']

        try:
            if task_type == 'video':
                return self._upload_video(task['segment_id'])
            elif task_type == 'metadata':
                return self._upload_metadata(task['data'])
            else:
                logger.warning(f"Unknown task type: {task_type}")
                return False

        except Exception as e:
            logger.error(f"Sync task execution error: {e}")
            return False

    def _upload_video(self, segment_id: str) -> bool:
        """上传视频片段（支持断点续传）"""
        # 获取视频数据
        video_data = self.video_cache.get_video_segment(segment_id)
        if not video_data:
            logger.warning(f"Video segment not found: {segment_id}")
            return False

        metadata = self.video_cache.get_metadata(segment_id)

        # 检查是否已部分上传
        upload_offset = metadata.get('upload_offset', 0)
        total_size = len(video_data)

        try:
            # 分块上传（支持断点续传）
            chunk_size = 1024 * 1024  # 1MB chunks
            uploaded = upload_offset

            while uploaded < total_size:
                chunk_end = min(uploaded + chunk_size, total_size)
                chunk_data = video_data[uploaded:chunk_end]

                # 上传分块
                response = requests.post(
                    f"{self.api_url}/videos/upload",
                    headers={
                        'X-API-Key': self.api_key,
                        'X-Device-ID': self.device_id,
                        'Content-Range': f'bytes {uploaded}-{chunk_end-1}/{total_size}'
                    },
                    json={
                        'segment_id': segment_id,
                        'metadata': metadata
                    },
                    files={'chunk': chunk_data},
                    timeout=30
                )

                if response.status_code not in [200, 201, 206]:
                    logger.error(f"Upload failed: {response.status_code}, {response.text}")
                    # 保存上传进度
                    metadata['upload_offset'] = uploaded
                    return False

                uploaded = chunk_end
                self.stats['bytes_uploaded'] += len(chunk_data)

                # 网络慢时降速
                if self.network_status == NetworkStatus.SLOW:
                    time.sleep(0.5)

            # 标记为已上传
            self.video_cache.mark_uploaded(segment_id)
            logger.info(f"Video uploaded successfully: {segment_id}, size={total_size} bytes")
            return True

        except requests.exceptions.RequestException as e:
            logger.error(f"Video upload error: {e}")
            # 保存上传进度
            metadata['upload_offset'] = uploaded
            return False

    def _upload_metadata(self, data: Dict) -> bool:
        """上传元数据"""
        try:
            response = requests.post(
                f"{self.api_url}/metadata",
                headers={
                    'X-API-Key': self.api_key,
                    'X-Device-ID': self.device_id,
                    'Content-Type': 'application/json'
                },
                json=data,
                timeout=10
            )

            if response.status_code in [200, 201]:
                logger.debug(f"Metadata uploaded successfully")
                return True
            else:
                logger.error(f"Metadata upload failed: {response.status_code}")
                return False

        except requests.exceptions.RequestException as e:
            logger.error(f"Metadata upload error: {e}")
            return False

    def _batch_sync_loop(self):
        """批量同步循环（处理积压的视频）"""
        while self.running:
            try:
                time.sleep(60)  # 每分钟检查一次

                # 仅在网络良好时批量同步
                if self.network_status != NetworkStatus.ONLINE:
                    continue

                # 获取待上传的视频
                pending_segments = self.video_cache.get_pending_uploads(limit=5)

                for segment_id in pending_segments:
                    self.queue_video_upload(segment_id, SyncPriority.LOW)

                if pending_segments:
                    logger.info(f"Queued {len(pending_segments)} pending videos for batch sync")

            except Exception as e:
                logger.error(f"Batch sync loop error: {e}")

    def get_sync_stats(self) -> Dict:
        """获取同步统计信息"""
        queue_sizes = {
            priority.name: self.sync_queues[priority].qsize()
            for priority in SyncPriority
        }

        return {
            **self.stats,
            'network_status': self.network_status.value,
            'queue_sizes': queue_sizes,
            'total_queued': sum(queue_sizes.values())
        }

    def shutdown(self):
        """关闭同步服务"""
        logger.info("Shutting down DataSyncService...")
        self.running = False

        # 等待队列清空（最多30秒）
        for priority in SyncPriority:
            try:
                self.sync_queues[priority].join()
            except:
                pass

        logger.info("DataSyncService shutdown complete")
