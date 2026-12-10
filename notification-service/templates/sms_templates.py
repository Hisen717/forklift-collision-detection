"""短信通知模板"""

# 阿里云短信模板
ALIYUN_TEMPLATES = {
    "collision_alert": {
        "template_code": "SMS_123456789",  # 需要在阿里云申请
        "description": "碰撞报警通知",
        "params": ["location", "time", "severity"]
    },
    "collision_critical": {
        "template_code": "SMS_123456790",
        "description": "严重碰撞报警",
        "params": ["location", "time", "casualties"]
    },
    "system_alert": {
        "template_code": "SMS_123456791",
        "description": "系统异常通知",
        "params": ["system", "error"]
    }
}

# 腾讯云短信模板
TENCENT_TEMPLATES = {
    "collision_alert": {
        "template_id": "123456",  # 需要在腾讯云申请
        "description": "碰撞报警通知",
        "params": ["location", "time", "severity"]
    },
    "collision_critical": {
        "template_id": "123457",
        "description": "严重碰撞报警",
        "params": ["location", "time", "casualties"]
    },
    "system_alert": {
        "template_id": "123458",
        "description": "系统异常通知",
        "params": ["system", "error"]
    }
}


def format_sms_content(template_name: str, params: dict, provider: str = "aliyun") -> dict:
    """
    格式化短信内容

    Args:
        template_name: 模板名称
        params: 参数字典
        provider: 服务提供商

    Returns:
        格式化后的模板信息
    """
    templates = ALIYUN_TEMPLATES if provider == "aliyun" else TENCENT_TEMPLATES

    if template_name not in templates:
        raise ValueError(f"未找到模板: {template_name}")

    template = templates[template_name]

    # 验证参数
    required_params = template["params"]
    for param in required_params:
        if param not in params:
            raise ValueError(f"缺少必需参数: {param}")

    return {
        "template_code": template.get("template_code") or template.get("template_id"),
        "params": params
    }
