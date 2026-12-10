"""
多模态数据融合分析
融合视频、速度、位置、环境等多种数据源进行碰撞分析
"""
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum


class DataSource(Enum):
    """数据源类型"""
    VIDEO = "video"
    SPEED_SENSOR = "speed_sensor"
    GPS = "gps"
    ACCELEROMETER = "accelerometer"
    GYROSCOPE = "gyroscope"
    PROXIMITY_SENSOR = "proximity_sensor"
    LOAD_SENSOR = "load_sensor"
    ENVIRONMENT = "environment"


@dataclass
class VideoData:
    """视频数据"""
    timestamp: datetime
    frame_id: int
    camera_id: str
    objects_detected: List[Dict]  # 检测到的对象
    collision_detected: bool
    confidence: float


@dataclass
class SensorData:
    """传感器数据"""
    timestamp: datetime
    source: DataSource
    value: float
    unit: str
    quality: float  # 数据质量 0-1


@dataclass
class EnvironmentData:
    """环境数据"""
    timestamp: datetime
    temperature: Optional[float] = None
    humidity: Optional[float] = None
    lighting_level: Optional[float] = None  # lux
    floor_condition: str = "dry"
    weather: str = "clear"


@dataclass
class FusedData:
    """融合后的数据"""
    timestamp: datetime
    event_id: str

    # 视频分析结果
    video_collision_prob: float = 0.0
    detected_objects: List[Dict] = None

    # 运动数据
    speed: Optional[float] = None
    acceleration: Optional[float] = None
    position: Optional[Tuple[float, float]] = None
    heading: Optional[float] = None

    # 叉车状态
    load_weight: Optional[float] = None
    fork_height: Optional[float] = None
    tilt_angle: Optional[float] = None

    # 环境数据
    environment: Optional[EnvironmentData] = None

    # 融合结果
    collision_probability: float = 0.0
    risk_level: str = "low"
    contributing_factors: List[str] = None

    # 数据质量
    data_completeness: float = 0.0
    fusion_confidence: float = 0.0


class MultimodalFusion:
    """多模态数据融合器"""

    def __init__(self):
        self.time_window = timedelta(seconds=5)  # 时间窗口
        self.weights = {
            DataSource.VIDEO: 0.35,
            DataSource.SPEED_SENSOR: 0.20,
            DataSource.PROXIMITY_SENSOR: 0.15,
            DataSource.ACCELEROMETER: 0.10,
            DataSource.GPS: 0.10,
            DataSource.ENVIRONMENT: 0.10
        }

    def fuse_data(
        self,
        video_data: List[VideoData],
        sensor_data: List[SensorData],
        environment_data: Optional[EnvironmentData] = None,
        event_id: str = ""
    ) -> FusedData:
        """融合多模态数据"""

        if not video_data and not sensor_data:
            raise ValueError("至少需要一种数据源")

        # 确定时间戳（使用最新的数据时间）
        timestamps = []
        if video_data:
            timestamps.extend([v.timestamp for v in video_data])
        if sensor_data:
            timestamps.extend([s.timestamp for s in sensor_data])

        timestamp = max(timestamps)

        # 提取视频信息
        video_collision_prob = 0.0
        detected_objects = []
        if video_data:
            video_collision_prob = self._analyze_video_data(video_data)
            detected_objects = self._extract_detected_objects(video_data)

        # 提取传感器数据
        speed, acceleration, position, heading = self._extract_motion_data(sensor_data)
        load_weight, fork_height, tilt_angle = self._extract_forklift_state(sensor_data)

        # 计算碰撞概率
        collision_prob = self._calculate_collision_probability(
            video_collision_prob,
            speed,
            acceleration,
            sensor_data,
            environment_data
        )

        # 评估风险等级
        risk_level = self._assess_risk_level(collision_prob, speed, environment_data)

        # 识别贡献因素
        contributing_factors = self._identify_contributing_factors(
            video_collision_prob,
            speed,
            acceleration,
            environment_data,
            tilt_angle
        )

        # 计算数据完整性和融合置信度
        data_completeness = self._calculate_data_completeness(video_data, sensor_data)
        fusion_confidence = self._calculate_fusion_confidence(
            video_data,
            sensor_data,
            data_completeness
        )

        return FusedData(
            timestamp=timestamp,
            event_id=event_id,
            video_collision_prob=video_collision_prob,
            detected_objects=detected_objects,
            speed=speed,
            acceleration=acceleration,
            position=position,
            heading=heading,
            load_weight=load_weight,
            fork_height=fork_height,
            tilt_angle=tilt_angle,
            environment=environment_data,
            collision_probability=collision_prob,
            risk_level=risk_level,
            contributing_factors=contributing_factors,
            data_completeness=data_completeness,
            fusion_confidence=fusion_confidence
        )

    def _analyze_video_data(self, video_data: List[VideoData]) -> float:
        """分析视频数据"""
        if not video_data:
            return 0.0

        # 使用最近的视频帧
        recent_frames = sorted(video_data, key=lambda x: x.timestamp, reverse=True)[:5]

        # 计算平均碰撞概率
        collision_probs = [
            frame.confidence if frame.collision_detected else 0.0
            for frame in recent_frames
        ]

        return np.mean(collision_probs) if collision_probs else 0.0

    def _extract_detected_objects(self, video_data: List[VideoData]) -> List[Dict]:
        """提取检测到的对象"""
        if not video_data:
            return []

        # 使用最新帧的检测结果
        latest_frame = max(video_data, key=lambda x: x.timestamp)
        return latest_frame.objects_detected

    def _extract_motion_data(
        self,
        sensor_data: List[SensorData]
    ) -> Tuple[Optional[float], Optional[float], Optional[Tuple[float, float]], Optional[float]]:
        """提取运动数据"""
        speed = None
        acceleration = None
        position = None
        heading = None

        for data in sensor_data:
            if data.source == DataSource.SPEED_SENSOR:
                speed = data.value
            elif data.source == DataSource.ACCELEROMETER:
                acceleration = data.value
            elif data.source == DataSource.GPS:
                # 假设GPS数据格式为 "lat,lon"
                if isinstance(data.value, str):
                    try:
                        lat, lon = map(float, data.value.split(','))
                        position = (lat, lon)
                    except:
                        pass
            elif data.source == DataSource.GYROSCOPE:
                heading = data.value

        return speed, acceleration, position, heading

    def _extract_forklift_state(
        self,
        sensor_data: List[SensorData]
    ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """提取叉车状态"""
        load_weight = None
        fork_height = None
        tilt_angle = None

        for data in sensor_data:
            if data.source == DataSource.LOAD_SENSOR:
                if data.unit == "kg":
                    load_weight = data.value
                elif data.unit == "m":
                    fork_height = data.value
                elif data.unit == "degree":
                    tilt_angle = data.value

        return load_weight, fork_height, tilt_angle

    def _calculate_collision_probability(
        self,
        video_prob: float,
        speed: Optional[float],
        acceleration: Optional[float],
        sensor_data: List[SensorData],
        environment: Optional[EnvironmentData]
    ) -> float:
        """计算综合碰撞概率"""

        # 基础概率来自视频分析
        prob = video_prob * self.weights[DataSource.VIDEO]

        # 速度因素
        if speed is not None:
            speed_risk = min(speed / 20.0, 1.0)  # 20 km/h为参考速度
            prob += speed_risk * self.weights[DataSource.SPEED_SENSOR]

        # 加速度因素（急刹车或急加速）
        if acceleration is not None:
            accel_risk = min(abs(acceleration) / 5.0, 1.0)  # 5 m/s²为参考
            prob += accel_risk * self.weights[DataSource.ACCELEROMETER]

        # 接近传感器
        proximity_data = [s for s in sensor_data if s.source == DataSource.PROXIMITY_SENSOR]
        if proximity_data:
            min_distance = min(s.value for s in proximity_data)
            proximity_risk = max(0, 1.0 - min_distance / 3.0)  # 3米为安全距离
            prob += proximity_risk * self.weights[DataSource.PROXIMITY_SENSOR]

        # 环境因素
        if environment:
            env_risk = 0.0
            if environment.floor_condition in ["wet", "icy"]:
                env_risk += 0.3
            if environment.lighting_level and environment.lighting_level < 100:  # lux
                env_risk += 0.2
            if environment.weather in ["rain", "snow", "fog"]:
                env_risk += 0.2

            prob += min(env_risk, 1.0) * self.weights[DataSource.ENVIRONMENT]

        return min(prob, 1.0)

    def _assess_risk_level(
        self,
        collision_prob: float,
        speed: Optional[float],
        environment: Optional[EnvironmentData]
    ) -> str:
        """评估风险等级"""

        # 基于碰撞概率
        if collision_prob >= 0.8:
            return "critical"
        elif collision_prob >= 0.6:
            return "high"
        elif collision_prob >= 0.4:
            return "medium"
        elif collision_prob >= 0.2:
            return "low"
        else:
            return "minimal"

    def _identify_contributing_factors(
        self,
        video_prob: float,
        speed: Optional[float],
        acceleration: Optional[float],
        environment: Optional[EnvironmentData],
        tilt_angle: Optional[float]
    ) -> List[str]:
        """识别贡献因素"""
        factors = []

        if video_prob > 0.5:
            factors.append("视觉检测到潜在碰撞")

        if speed and speed > 15:
            factors.append(f"速度过快 ({speed:.1f} km/h)")

        if acceleration and abs(acceleration) > 3:
            factors.append(f"急{'刹车' if acceleration < 0 else '加速'}")

        if environment:
            if environment.floor_condition in ["wet", "icy"]:
                factors.append(f"地面{environment.floor_condition}")
            if environment.lighting_level and environment.lighting_level < 100:
                factors.append("照明不足")

        if tilt_angle and abs(tilt_angle) > 10:
            factors.append(f"倾斜角度过大 ({tilt_angle:.1f}°)")

        return factors

    def _calculate_data_completeness(
        self,
        video_data: List[VideoData],
        sensor_data: List[SensorData]
    ) -> float:
        """计算数据完整性"""
        available_sources = set()

        if video_data:
            available_sources.add(DataSource.VIDEO)

        for data in sensor_data:
            available_sources.add(data.source)

        total_sources = len(DataSource)
        return len(available_sources) / total_sources

    def _calculate_fusion_confidence(
        self,
        video_data: List[VideoData],
        sensor_data: List[SensorData],
        data_completeness: float
    ) -> float:
        """计算融合置信度"""

        # 基于数据完整性
        confidence = data_completeness * 0.5

        # 基于数据质量
        if video_data:
            avg_video_conf = np.mean([v.confidence for v in video_data])
            confidence += avg_video_conf * 0.3

        if sensor_data:
            avg_sensor_quality = np.mean([s.quality for s in sensor_data])
            confidence += avg_sensor_quality * 0.2

        return min(confidence, 1.0)


if __name__ == "__main__":
    # 示例使用
    fusion = MultimodalFusion()

    # 模拟视频数据
    video_data = [
        VideoData(
            timestamp=datetime.now(),
            frame_id=1000,
            camera_id="CAM-01",
            objects_detected=[
                {"type": "person", "distance": 2.5, "confidence": 0.9},
                {"type": "obstacle", "distance": 1.8, "confidence": 0.85}
            ],
            collision_detected=True,
            confidence=0.75
        )
    ]

    # 模拟传感器数据
    sensor_data = [
        SensorData(datetime.now(), DataSource.SPEED_SENSOR, 18.5, "km/h", 0.95),
        SensorData(datetime.now(), DataSource.ACCELEROMETER, -2.5, "m/s²", 0.9),
        SensorData(datetime.now(), DataSource.PROXIMITY_SENSOR, 1.5, "m", 0.92),
        SensorData(datetime.now(), DataSource.LOAD_SENSOR, 850, "kg", 0.88)
    ]

    # 模拟环境数据
    environment = EnvironmentData(
        timestamp=datetime.now(),
        temperature=22.0,
        humidity=65.0,
        lighting_level=150.0,
        floor_condition="dry",
        weather="clear"
    )

    # 融合数据
    fused = fusion.fuse_data(video_data, sensor_data, environment, "EVT-001")

    print("多模态数据融合结果:")
    print(f"  碰撞概率: {fused.collision_probability:.2%}")
    print(f"  风险等级: {fused.risk_level}")
    print(f"  速度: {fused.speed} km/h")
    print(f"  贡献因素: {', '.join(fused.contributing_factors)}")
    print(f"  数据完整性: {fused.data_completeness:.2%}")
    print(f"  融合置信度: {fused.fusion_confidence:.2%}")
