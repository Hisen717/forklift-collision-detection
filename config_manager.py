"""
配置管理模块
负责加载和管理系统配置
"""
import yaml
import os
from pathlib import Path
from typing import Dict, Any


class ConfigManager:
    """配置管理器"""

    def __init__(self, config_path: str = None):
        """
        初始化配置管理器

        Args:
            config_path: 配置文件路径，默认为项目根目录的config.yaml
        """
        if config_path is None:
            # 获取项目根目录
            current_dir = Path(__file__).parent
            config_path = current_dir / "config.yaml"

        self.config_path = Path(config_path)
        self.config = self._load_config()
        self._validate_paths()

    def _load_config(self) -> Dict[str, Any]:
        """加载配置文件"""
        if not self.config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {self.config_path}")

        with open(self.config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        return config

    def _validate_paths(self):
        """验证和创建必要的目录"""
        # 获取项目根目录
        root_dir = self.config_path.parent

        # 创建输出目录
        output_dir = root_dir / self.config['data']['output_dir']
        output_dir.mkdir(parents=True, exist_ok=True)

        # 创建缓存目录
        cache_dir = root_dir / self.config['data']['cache_dir']
        cache_dir.mkdir(parents=True, exist_ok=True)

    def get(self, key: str, default=None) -> Any:
        """
        获取配置项

        Args:
            key: 配置键，支持点号分隔的嵌套键，如 'models.yolo.weights'
            default: 默认值

        Returns:
            配置值
        """
        keys = key.split('.')
        value = self.config

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default

        return value

    def get_model_path(self, model_name: str) -> Path:
        """
        获取模型路径（绝对路径）

        Args:
            model_name: 模型名称 (yolo, temporal, classifier)

        Returns:
            模型路径
        """
        root_dir = self.config_path.parent

        if model_name == 'yolo':
            rel_path = self.config['models']['yolo']['weights']
        elif model_name == 'temporal':
            rel_path = self.config['models']['temporal']['checkpoint']
        elif model_name == 'classifier':
            rel_path = self.config['models']['classifier']['checkpoint']
        else:
            raise ValueError(f"未知的模型名称: {model_name}")

        return root_dir / rel_path

    def get_video_dir(self) -> Path:
        """获取视频目录路径"""
        root_dir = self.config_path.parent
        return root_dir / self.config['data']['video_dir']

    def get_output_dir(self) -> Path:
        """获取输出目录路径"""
        root_dir = self.config_path.parent
        return root_dir / self.config['data']['output_dir']

    def get_cache_dir(self) -> Path:
        """获取缓存目录路径"""
        root_dir = self.config_path.parent
        return root_dir / self.config['data']['cache_dir']

    def update(self, key: str, value: Any):
        """
        更新配置项

        Args:
            key: 配置键
            value: 新值
        """
        keys = key.split('.')
        config = self.config

        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        config[keys[-1]] = value

    def save(self):
        """保存配置到文件"""
        with open(self.config_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, allow_unicode=True, default_flow_style=False)


# 全局配置实例
_config_manager = None


def get_config(config_path: str = None) -> ConfigManager:
    """
    获取全局配置管理器实例

    Args:
        config_path: 配置文件路径

    Returns:
        ConfigManager实例
    """
    global _config_manager

    if _config_manager is None:
        _config_manager = ConfigManager(config_path)

    return _config_manager


def reset_config():
    """重置全局配置实例"""
    global _config_manager
    _config_manager = None
