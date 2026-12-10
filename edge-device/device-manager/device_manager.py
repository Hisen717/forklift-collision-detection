"""
设备管理与OTA更新模块
负责设备注册、健康监控、远程配置和OTA更新
"""

import os
import sys
import time
import json
import hashlib
import subprocess
import requests
from pathlib import Path
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)


class DeviceManager:
    """设备管理器"""

    def __init__(self, config: Dict):
        """
        初始化设备管理器

        Args:
            config: 配置字典
        """
        self.config = config
        self.device_id = config['device']['id']
        self.api_url = config['cloud']['api_url']
        self.api_key = config['cloud']['api_key']

        # 设备信息
        self.device_info = self._collect_device_info()

        # 注册设备
        self._register_device()

        logger.info(f"DeviceManager initialized for device: {self.device_id}")

    def _collect_device_info(self) -> Dict:
        """收集设备信息"""
        info = {
            'device_id': self.device_id,
            'device_name': self.config['device']['name'],
            'location': self.config['device'].get('location', {}),
            'hardware': self.config['device'].get('hardware', {}),
            'software': {
                'os': self._get_os_info(),
                'python_version': sys.version,
                'app_version': self._get_app_version()
            },
            'network': self._get_network_info(),
            'timestamp': time.time()
        }

        return info

    def _get_os_info(self) -> str:
        """获取操作系统信息"""
        try:
            with open('/etc/os-release', 'r') as f:
                lines = f.readlines()
                for line in lines:
                    if line.startswith('PRETTY_NAME'):
                        return line.split('=')[1].strip().strip('"')
        except:
            pass
        return "Unknown"

    def _get_app_version(self) -> str:
        """获取应用版本"""
        version_file = Path(__file__).parent.parent / 'VERSION'
        if version_file.exists():
            return version_file.read_text().strip()
        return "unknown"

    def _get_network_info(self) -> Dict:
        """获取网络信息"""
        try:
            # 获取IP地址
            result = subprocess.run(['hostname', '-I'], capture_output=True, text=True)
            ip_addresses = result.stdout.strip().split()

            return {
                'ip_addresses': ip_addresses,
                'primary_interface': self.config['network'].get('primary', 'eth0')
            }
        except:
            return {}

    def _register_device(self):
        """向云端注册设备"""
        try:
            response = requests.post(
                f"{self.api_url}/devices/register",
                headers={
                    'X-API-Key': self.api_key,
                    'Content-Type': 'application/json'
                },
                json=self.device_info,
                timeout=10
            )

            if response.status_code in [200, 201]:
                logger.info(f"Device registered successfully: {self.device_id}")
            else:
                logger.warning(f"Device registration failed: {response.status_code}")

        except Exception as e:
            logger.error(f"Device registration error: {e}")

    def report_health(self) -> Dict:
        """报告设备健康状态"""
        health_data = {
            'device_id': self.device_id,
            'timestamp': time.time(),
            'status': 'online',
            'metrics': self._collect_metrics()
        }

        try:
            response = requests.post(
                f"{self.api_url}/devices/{self.device_id}/health",
                headers={
                    'X-API-Key': self.api_key,
                    'Content-Type': 'application/json'
                },
                json=health_data,
                timeout=10
            )

            if response.status_code == 200:
                logger.debug("Health report sent successfully")
                return response.json()
            else:
                logger.warning(f"Health report failed: {response.status_code}")

        except Exception as e:
            logger.error(f"Health report error: {e}")

        return {}

    def _collect_metrics(self) -> Dict:
        """收集设备指标"""
        metrics = {}

        # CPU使用率
        try:
            with open('/proc/loadavg', 'r') as f:
                load = f.read().split()
                metrics['cpu_load'] = {
                    '1min': float(load[0]),
                    '5min': float(load[1]),
                    '15min': float(load[2])
                }
        except:
            pass

        # 内存使用
        try:
            with open('/proc/meminfo', 'r') as f:
                meminfo = {}
                for line in f:
                    parts = line.split(':')
                    if len(parts) == 2:
                        key = parts[0].strip()
                        value = int(parts[1].strip().split()[0])
                        meminfo[key] = value

                total = meminfo.get('MemTotal', 0)
                available = meminfo.get('MemAvailable', 0)
                used = total - available

                metrics['memory'] = {
                    'total_kb': total,
                    'used_kb': used,
                    'available_kb': available,
                    'usage_percent': (used / total * 100) if total > 0 else 0
                }
        except:
            pass

        # 磁盘使用
        try:
            result = subprocess.run(['df', '-k', '/'], capture_output=True, text=True)
            lines = result.stdout.strip().split('\n')
            if len(lines) > 1:
                parts = lines[1].split()
                metrics['disk'] = {
                    'total_kb': int(parts[1]),
                    'used_kb': int(parts[2]),
                    'available_kb': int(parts[3]),
                    'usage_percent': int(parts[4].rstrip('%'))
                }
        except:
            pass

        # GPU状态 (Jetson)
        try:
            result = subprocess.run(['tegrastats', '--interval', '1000', '--stop'],
                                  capture_output=True, text=True, timeout=2)
            # 解析tegrastats输出
            # 这里简化处理，实际需要解析复杂的输出格式
            metrics['gpu'] = {'available': True}
        except:
            metrics['gpu'] = {'available': False}

        # 温度
        try:
            thermal_zones = Path('/sys/class/thermal').glob('thermal_zone*')
            temps = []
            for zone in thermal_zones:
                temp_file = zone / 'temp'
                if temp_file.exists():
                    temp = int(temp_file.read_text().strip()) / 1000.0
                    temps.append(temp)

            if temps:
                metrics['temperature'] = {
                    'current': max(temps),
                    'average': sum(temps) / len(temps)
                }
        except:
            pass

        return metrics

    def check_for_updates(self) -> Optional[Dict]:
        """检查是否有可用更新"""
        try:
            current_version = self._get_app_version()

            response = requests.get(
                f"{self.api_url}/devices/{self.device_id}/updates",
                headers={'X-API-Key': self.api_key},
                params={'current_version': current_version},
                timeout=10
            )

            if response.status_code == 200:
                update_info = response.json()
                if update_info.get('update_available'):
                    logger.info(f"Update available: {update_info['version']}")
                    return update_info

        except Exception as e:
            logger.error(f"Update check error: {e}")

        return None

    def download_update(self, update_info: Dict) -> Optional[Path]:
        """下载更新包"""
        download_url = update_info['download_url']
        version = update_info['version']
        checksum = update_info['checksum']

        update_dir = Path('/tmp/forklift-updates')
        update_dir.mkdir(exist_ok=True)

        update_file = update_dir / f"update-{version}.tar.gz"

        try:
            logger.info(f"Downloading update: {version}")

            response = requests.get(download_url, stream=True, timeout=300)
            response.raise_for_status()

            total_size = int(response.headers.get('content-length', 0))
            downloaded = 0

            with open(update_file, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    downloaded += len(chunk)

                    # 报告进度
                    if total_size > 0:
                        progress = (downloaded / total_size) * 100
                        if downloaded % (1024 * 1024) == 0:  # 每MB报告一次
                            logger.info(f"Download progress: {progress:.1f}%")

            # 验证校验和
            if not self._verify_checksum(update_file, checksum):
                logger.error("Update checksum verification failed")
                update_file.unlink()
                return None

            logger.info(f"Update downloaded successfully: {update_file}")
            return update_file

        except Exception as e:
            logger.error(f"Update download error: {e}")
            if update_file.exists():
                update_file.unlink()
            return None

    def install_update(self, update_file: Path) -> bool:
        """安装更新"""
        try:
            logger.info(f"Installing update: {update_file}")

            # 备份当前版本
            backup_dir = Path('/opt/forklift-detection-backup')
            app_dir = Path('/opt/forklift-detection')

            if backup_dir.exists():
                subprocess.run(['rm', '-rf', str(backup_dir)], check=True)

            subprocess.run(['cp', '-r', str(app_dir), str(backup_dir)], check=True)
            logger.info("Current version backed up")

            # 解压更新包
            subprocess.run(['tar', '-xzf', str(update_file), '-C', str(app_dir)],
                         check=True)
            logger.info("Update extracted")

            # 运行更新脚本（如果存在）
            update_script = app_dir / 'scripts' / 'post-update.sh'
            if update_script.exists():
                subprocess.run(['bash', str(update_script)], check=True)
                logger.info("Post-update script executed")

            # 重启服务
            logger.info("Restarting service...")
            subprocess.run(['systemctl', 'restart', 'forklift-detection'], check=True)

            logger.info("Update installed successfully")
            return True

        except Exception as e:
            logger.error(f"Update installation error: {e}")

            # 回滚
            logger.info("Rolling back to previous version...")
            try:
                subprocess.run(['rm', '-rf', str(app_dir)], check=True)
                subprocess.run(['mv', str(backup_dir), str(app_dir)], check=True)
                subprocess.run(['systemctl', 'restart', 'forklift-detection'], check=True)
                logger.info("Rollback completed")
            except Exception as rollback_error:
                logger.critical(f"Rollback failed: {rollback_error}")

            return False

    def _verify_checksum(self, file_path: Path, expected_checksum: str) -> bool:
        """验证文件校验和"""
        try:
            sha256_hash = hashlib.sha256()
            with open(file_path, 'rb') as f:
                for chunk in iter(lambda: f.read(4096), b''):
                    sha256_hash.update(chunk)

            actual_checksum = sha256_hash.hexdigest()
            return actual_checksum == expected_checksum

        except Exception as e:
            logger.error(f"Checksum verification error: {e}")
            return False

    def fetch_remote_config(self) -> Optional[Dict]:
        """获取远程配置"""
        try:
            response = requests.get(
                f"{self.api_url}/devices/{self.device_id}/config",
                headers={'X-API-Key': self.api_key},
                timeout=10
            )

            if response.status_code == 200:
                remote_config = response.json()
                logger.info("Remote config fetched successfully")
                return remote_config

        except Exception as e:
            logger.error(f"Remote config fetch error: {e}")

        return None

    def apply_remote_config(self, remote_config: Dict) -> bool:
        """应用远程配置"""
        try:
            # 备份当前配置
            config_dir = Path('/opt/forklift-detection/config')
            backup_file = config_dir / 'device.yaml.backup'

            current_config_file = config_dir / 'device.yaml'
            if current_config_file.exists():
                subprocess.run(['cp', str(current_config_file), str(backup_file)],
                             check=True)

            # 写入新配置
            import yaml
            with open(current_config_file, 'w') as f:
                yaml.dump(remote_config, f)

            logger.info("Remote config applied successfully")

            # 重启服务以应用配置
            subprocess.run(['systemctl', 'restart', 'forklift-detection'], check=True)

            return True

        except Exception as e:
            logger.error(f"Remote config apply error: {e}")
            return False


class OTAUpdateManager:
    """OTA更新管理器"""

    def __init__(self, device_manager: DeviceManager):
        """
        初始化OTA更新管理器

        Args:
            device_manager: 设备管理器实例
        """
        self.device_manager = device_manager
        self.check_interval = 3600  # 每小时检查一次
        self.last_check = 0

        logger.info("OTAUpdateManager initialized")

    def auto_update_loop(self):
        """自动更新循环"""
        while True:
            try:
                time.sleep(self.check_interval)

                # 检查更新
                update_info = self.device_manager.check_for_updates()

                if update_info:
                    # 下载更新
                    update_file = self.device_manager.download_update(update_info)

                    if update_file:
                        # 安装更新
                        success = self.device_manager.install_update(update_file)

                        if success:
                            logger.info("OTA update completed successfully")
                        else:
                            logger.error("OTA update failed")

                        # 清理更新文件
                        update_file.unlink()

            except Exception as e:
                logger.error(f"Auto update loop error: {e}")
