"""邮件通知模板"""

from jinja2 import Template


# 碰撞报警邮件模板
COLLISION_ALERT_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <style>
        body { font-family: Arial, sans-serif; line-height: 1.6; color: #333; }
        .container { max-width: 600px; margin: 0 auto; padding: 20px; }
        .header { background-color: #f44336; color: white; padding: 20px; text-align: center; }
        .content { background-color: #f9f9f9; padding: 20px; margin-top: 20px; }
        .info-row { margin: 10px 0; }
        .label { font-weight: bold; color: #555; }
        .value { color: #333; }
        .severity-high { color: #f44336; font-weight: bold; }
        .severity-medium { color: #ff9800; font-weight: bold; }
        .severity-low { color: #4caf50; font-weight: bold; }
        .footer { margin-top: 20px; padding-top: 20px; border-top: 1px solid #ddd; font-size: 12px; color: #777; }
        .button { display: inline-block; padding: 10px 20px; background-color: #2196f3; color: white; text-decoration: none; border-radius: 4px; margin-top: 15px; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>⚠️ 叉车碰撞报警</h1>
        </div>
        <div class="content">
            <div class="info-row">
                <span class="label">发生时间：</span>
                <span class="value">{{ time }}</span>
            </div>
            <div class="info-row">
                <span class="label">发生地点：</span>
                <span class="value">{{ location }}</span>
            </div>
            <div class="info-row">
                <span class="label">严重程度：</span>
                <span class="value severity-{{ severity_class }}">{{ severity }}</span>
            </div>
            <div class="info-row">
                <span class="label">叉车编号：</span>
                <span class="value">{{ forklift_id }}</span>
            </div>
            {% if casualties %}
            <div class="info-row">
                <span class="label">人员伤亡：</span>
                <span class="value severity-high">{{ casualties }}</span>
            </div>
            {% endif %}
            <div class="info-row">
                <span class="label">详细描述：</span>
                <span class="value">{{ description }}</span>
            </div>
            <a href="{{ dashboard_url }}" class="button">查看详情</a>
        </div>
        <div class="footer">
            <p>此邮件由叉车安全监控系统自动发送，请勿回复。</p>
            <p>如有疑问，请联系系统管理员。</p>
        </div>
    </div>
</body>
</html>
"""

# 系统异常邮件模板
SYSTEM_ALERT_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <style>
        body { font-family: Arial, sans-serif; line-height: 1.6; color: #333; }
        .container { max-width: 600px; margin: 0 auto; padding: 20px; }
        .header { background-color: #ff9800; color: white; padding: 20px; text-align: center; }
        .content { background-color: #f9f9f9; padding: 20px; margin-top: 20px; }
        .info-row { margin: 10px 0; }
        .label { font-weight: bold; color: #555; }
        .value { color: #333; }
        .footer { margin-top: 20px; padding-top: 20px; border-top: 1px solid #ddd; font-size: 12px; color: #777; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🔧 系统异常通知</h1>
        </div>
        <div class="content">
            <div class="info-row">
                <span class="label">系统模块：</span>
                <span class="value">{{ system }}</span>
            </div>
            <div class="info-row">
                <span class="label">异常时间：</span>
                <span class="value">{{ time }}</span>
            </div>
            <div class="info-row">
                <span class="label">错误信息：</span>
                <span class="value">{{ error }}</span>
            </div>
        </div>
        <div class="footer">
            <p>此邮件由叉车安全监控系统自动发送，请勿回复。</p>
        </div>
    </div>
</body>
</html>
"""


def render_collision_alert_email(data: dict) -> tuple[str, str]:
    """
    渲染碰撞报警邮件

    Args:
        data: 邮件数据

    Returns:
        (subject, html_content)
    """
    # 根据严重程度设置CSS类
    severity_map = {
        "高": "high",
        "中": "medium",
        "低": "low",
        "high": "high",
        "medium": "medium",
        "low": "low"
    }

    data["severity_class"] = severity_map.get(data.get("severity", "medium"), "medium")

    template = Template(COLLISION_ALERT_TEMPLATE)
    html_content = template.render(**data)

    subject = f"【紧急】叉车碰撞报警 - {data.get('location', '未知位置')}"

    return subject, html_content


def render_system_alert_email(data: dict) -> tuple[str, str]:
    """
    渲染系统异常邮件

    Args:
        data: 邮件数据

    Returns:
        (subject, html_content)
    """
    template = Template(SYSTEM_ALERT_TEMPLATE)
    html_content = template.render(**data)

    subject = f"【系统异常】{data.get('system', '未知系统')}"

    return subject, html_content
