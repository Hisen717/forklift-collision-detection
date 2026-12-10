from typing import List, Dict, Any, Optional
from enum import Enum
from datetime import datetime, time


class SeverityLevel(str, Enum):
    """严重程度级别"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class NotificationRule:
    """通知规则"""

    def __init__(
        self,
        rule_id: str,
        name: str,
        enabled: bool = True,
        priority: int = 0
    ):
        self.rule_id = rule_id
        self.name = name
        self.enabled = enabled
        self.priority = priority

    def should_notify(self, event: Dict[str, Any]) -> bool:
        """
        判断是否应该发送通知

        Args:
            event: 事件数据

        Returns:
            是否应该通知
        """
        raise NotImplementedError

    def get_channels(self, event: Dict[str, Any]) -> List[str]:
        """
        获取应该使用的通知渠道

        Args:
            event: 事件数据

        Returns:
            渠道列表
        """
        raise NotImplementedError

    def get_recipients(self, event: Dict[str, Any]) -> Dict[str, List[str]]:
        """
        获取接收人列表

        Args:
            event: 事件数据

        Returns:
            {channel: [recipients]}
        """
        raise NotImplementedError


class SeverityBasedRule(NotificationRule):
    """基于严重程度的通知规则"""

    def __init__(
        self,
        rule_id: str,
        name: str,
        min_severity: SeverityLevel,
        channels: List[str],
        recipients: Dict[str, List[str]],
        enabled: bool = True,
        priority: int = 0
    ):
        super().__init__(rule_id, name, enabled, priority)
        self.min_severity = min_severity
        self.channels = channels
        self.recipients = recipients

        # 严重程度权重
        self.severity_weights = {
            SeverityLevel.LOW: 1,
            SeverityLevel.MEDIUM: 2,
            SeverityLevel.HIGH: 3,
            SeverityLevel.CRITICAL: 4
        }

    def should_notify(self, event: Dict[str, Any]) -> bool:
        """判断是否应该通知"""
        if not self.enabled:
            return False

        event_severity = event.get("severity", "low")
        if isinstance(event_severity, str):
            event_severity = SeverityLevel(event_severity.lower())

        return self.severity_weights[event_severity] >= self.severity_weights[self.min_severity]

    def get_channels(self, event: Dict[str, Any]) -> List[str]:
        """获取通知渠道"""
        return self.channels

    def get_recipients(self, event: Dict[str, Any]) -> Dict[str, List[str]]:
        """获取接收人"""
        return self.recipients


class TimeBasedRule(NotificationRule):
    """基于时间的通知规则"""

    def __init__(
        self,
        rule_id: str,
        name: str,
        start_time: time,
        end_time: time,
        channels: List[str],
        recipients: Dict[str, List[str]],
        enabled: bool = True,
        priority: int = 0
    ):
        super().__init__(rule_id, name, enabled, priority)
        self.start_time = start_time
        self.end_time = end_time
        self.channels = channels
        self.recipients = recipients

    def should_notify(self, event: Dict[str, Any]) -> bool:
        """判断是否应该通知"""
        if not self.enabled:
            return False

        current_time = datetime.now().time()

        # 处理跨午夜的情况
        if self.start_time <= self.end_time:
            return self.start_time <= current_time <= self.end_time
        else:
            return current_time >= self.start_time or current_time <= self.end_time

    def get_channels(self, event: Dict[str, Any]) -> List[str]:
        """获取通知渠道"""
        return self.channels

    def get_recipients(self, event: Dict[str, Any]) -> Dict[str, List[str]]:
        """获取接收人"""
        return self.recipients


class LocationBasedRule(NotificationRule):
    """基于位置的通知规则"""

    def __init__(
        self,
        rule_id: str,
        name: str,
        locations: List[str],
        channels: List[str],
        recipients: Dict[str, List[str]],
        enabled: bool = True,
        priority: int = 0
    ):
        super().__init__(rule_id, name, enabled, priority)
        self.locations = locations
        self.channels = channels
        self.recipients = recipients

    def should_notify(self, event: Dict[str, Any]) -> bool:
        """判断是否应该通知"""
        if not self.enabled:
            return False

        event_location = event.get("location", "")
        return any(loc in event_location for loc in self.locations)

    def get_channels(self, event: Dict[str, Any]) -> List[str]:
        """获取通知渠道"""
        return self.channels

    def get_recipients(self, event: Dict[str, Any]) -> Dict[str, List[str]]:
        """获取接收人"""
        return self.recipients


class NotificationEngine:
    """通知规则引擎"""

    def __init__(self):
        self.rules: List[NotificationRule] = []

    def add_rule(self, rule: NotificationRule):
        """添加规则"""
        self.rules.append(rule)
        # 按优先级排序
        self.rules.sort(key=lambda r: r.priority, reverse=True)

    def remove_rule(self, rule_id: str):
        """移除规则"""
        self.rules = [r for r in self.rules if r.rule_id != rule_id]

    def get_rule(self, rule_id: str) -> Optional[NotificationRule]:
        """获取规则"""
        for rule in self.rules:
            if rule.rule_id == rule_id:
                return rule
        return None

    def evaluate(self, event: Dict[str, Any]) -> Dict[str, Any]:
        """
        评估事件，确定通知策略

        Args:
            event: 事件数据

        Returns:
            {
                "should_notify": bool,
                "channels": List[str],
                "recipients": Dict[str, List[str]],
                "matched_rules": List[str]
            }
        """
        matched_rules = []
        all_channels = set()
        all_recipients = {}

        for rule in self.rules:
            if rule.should_notify(event):
                matched_rules.append(rule.rule_id)

                # 收集渠道
                channels = rule.get_channels(event)
                all_channels.update(channels)

                # 收集接收人
                recipients = rule.get_recipients(event)
                for channel, recipient_list in recipients.items():
                    if channel not in all_recipients:
                        all_recipients[channel] = set()
                    all_recipients[channel].update(recipient_list)

        # 转换set为list
        for channel in all_recipients:
            all_recipients[channel] = list(all_recipients[channel])

        return {
            "should_notify": len(matched_rules) > 0,
            "channels": list(all_channels),
            "recipients": all_recipients,
            "matched_rules": matched_rules
        }


# 预定义规则
def create_default_rules() -> NotificationEngine:
    """创建默认规则"""
    engine = NotificationEngine()

    # 规则1: 严重碰撞 - 所有渠道通知
    engine.add_rule(SeverityBasedRule(
        rule_id="critical_collision",
        name="严重碰撞报警",
        min_severity=SeverityLevel.CRITICAL,
        channels=["sms", "email", "wechat", "dingtalk"],
        recipients={
            "sms": ["13800138000"],  # 示例手机号
            "email": ["admin@example.com"],
            "wechat": ["@all"],
            "dingtalk": ["@all"]
        },
        priority=100
    ))

    # 规则2: 高危碰撞 - 短信+企业微信
    engine.add_rule(SeverityBasedRule(
        rule_id="high_collision",
        name="高危碰撞报警",
        min_severity=SeverityLevel.HIGH,
        channels=["sms", "wechat"],
        recipients={
            "sms": ["13800138000"],
            "wechat": ["user1", "user2"]
        },
        priority=80
    ))

    # 规则3: 中等碰撞 - 邮件+企业微信
    engine.add_rule(SeverityBasedRule(
        rule_id="medium_collision",
        name="中等碰撞报警",
        min_severity=SeverityLevel.MEDIUM,
        channels=["email", "wechat"],
        recipients={
            "email": ["safety@example.com"],
            "wechat": ["user1"]
        },
        priority=50
    ))

    # 规则4: 夜间碰撞 - 增强通知
    engine.add_rule(TimeBasedRule(
        rule_id="night_collision",
        name="夜间碰撞报警",
        start_time=time(22, 0),
        end_time=time(6, 0),
        channels=["sms", "wechat"],
        recipients={
            "sms": ["13800138000"],
            "wechat": ["night_duty"]
        },
        priority=90
    ))

    return engine
