"""
边缘设备主程序入口
整合视频采集、AI推理、缓存管理、数据同步等功能
"""

import os
import sys
import time
import yaml
import logging
import signal
from pathlib import Path
from typing import Dict
from dotenv import load_dotenv

# 导入模块
from cache.video_cache import VideoCache, MetadataCache
from sync.data_sync import DataSyncService, SyncPriority
from device_manager.device_manager import DeviceManager, OTAUpdateManager

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[
        logging.FileHandler('/opt/forklift-detection/logs/app.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)


class EdgeApplication:
    """边缘应用主类"""

    def __init__(self, config_dir: str = "/opt/forklift-detection/config"):
        """初始化应用"""
        logger.info("Initializing Edge Application...")

        # 加载环境变量
        load_dotenv()

        # 加载配置
        self.config = self._load_config(config_dir)

        # 初始化组件
        self.video_cache = VideoCache(
            cache_dir=self.config['cache']['video_dir'],
            max_size_gb=self.config['cache']['max_size_gb'],
            retention_days=self.config['cache']['retention_days']
        )

        self.metadata_cache = MetadataCache(
            cache_dir=self.config['cache']['metadata_dir']
        )

        self.sync_service = DataSyncService(
            config=self.config,
            video_cache=self.video_cache,
            metadata_cache=self.metadata_cache
        )

        self.device_manager = DeviceManager(self.config)

        self.ota_manager = OTAUpdateManager(self.device_manager)

        # 运行标志
        self.running = True

        # 注册信号处理
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        logger.info("Edge Application initialized successfully")

    def _load_config(self, config_dir: str) -> Dict:
        """加载配置文件"""
        config_path = Path(config_dir)

        # 加载设备配置
        with open(config_path / 'device.yaml', 'r') as f:
            device_config = yaml.safe_load(f)

        # 加载摄像头配置
        with open(config_path / 'cameras.yaml', 'r') as f:
            camera_config = yaml.safe_load(f)

        # 加载推理配置
        with open(config_path / 'inference.yaml', 'r') as f:
            inference_config = yaml.safe_load(f)

        # 合并配置
        config = {
            **device_config,
            'cameras': camera_config['cameras'],
            'inference': inference_config
        }

        # 替换环境变量
        config['cloud']['api_key'] = os.getenv('CLOUD_API_KEY', config['cloud']['api_key'])
        config['cloud']['mqtt_password'] = os.getenv('MQTT_PASSWORD', config['cloud']['mqtt_password'])

        return config

    def run(self):
        """运行主循环"""
        logger.info("Starting Edge Application main loop...")

        # 启动OTA更新线程
        import threading
        ota_thread = threading.Thread(target=self.ota_manager.auto_update_loop, daemon=True)
        ota_thread.start()

        # 健康报告线程
        health_thread = threading.Thread(target=self._health_report_loop, daemon=True)
        health_thread.start()

        # 主循环（这里简化，实际应包含视频采集和推理）
        while self.running:
            try:
                # 模拟检测结果
                # 实际应用中，这里会从推理引擎获取结果
                time.sleep(1)

                # 定期报告统计信息
                if int(time.time()) % 60 == 0:
                    self._log_stats()

            except Exception as e:
                logger.error(f"Main loop error: {e}", exc_info=True)
                time.sleep(5)

        logger.info("Edge Application stopped")

    def _health_report_loop(self):
        """健康报告循环"""
        while self.running:
            try:
                # 每5分钟报告一次
                time.sleep(300)

                health_data = self.device_manager.report_health()
                logger.debug(f"Health report sent: {health_data}")

            except Exception as e:
                logger.error(f"Health report error: {e}")

    def _log_stats(self):
        """记录统计信息"""
        try:
            cache_stats = self.video_cache.get_cache_stats()
            sync_stats = self.sync_service.get_sync_stats()

            logger.info(
                f"Stats - Cache: {cache_stats['total_segments']} segments "
                f"({cache_stats['total_size_gb']:.2f}GB), "
                f"Sync: {sync_stats['total_synced']} synced, "
                f"{sync_stats['total_queued']} queued, "
                f"Network: {sync_stats['network_status']}"
            )

        except Exception as e:
            logger.error(f"Stats logging error: {e}")

    def _signal_handler(self, signum, frame):
        """信号处理器"""
        logger.info(f"Received signal {signum}, shutting down...")
        self.running = False

        # 关闭同步服务
        self.sync_service.shutdown()

        sys.exit(0)


def main():
    """主函数"""
    try:
        # 创建应用实例
        app = EdgeApplication()

        # 运行应用
        app.run()

    except Exception as e:
        logger.critical(f"Application failed to start: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
