from typing import Optional, Dict, Any
import json
from aliyunsdkcore.client import AcsClient
from aliyunsdkdysmsapi.request.v20170525 import SendSmsRequest
from tencentcloud.common import credential
from tencentcloud.sms.v20210111 import sms_client, models
from ..core.config import settings


class SMSChannel:
    """短信通知渠道"""

    def __init__(self, provider: str = "aliyun"):
        """
        初始化短信渠道

        Args:
            provider: 短信服务提供商 (aliyun/tencent)
        """
        self.provider = provider

        if provider == "aliyun":
            if not settings.ALIYUN_ACCESS_KEY_ID or not settings.ALIYUN_ACCESS_KEY_SECRET:
                raise ValueError("阿里云短信配置不完整")
            self.client = AcsClient(
                settings.ALIYUN_ACCESS_KEY_ID,
                settings.ALIYUN_ACCESS_KEY_SECRET,
                settings.ALIYUN_SMS_REGION
            )
        elif provider == "tencent":
            if not settings.TENCENT_SECRET_ID or not settings.TENCENT_SECRET_KEY:
                raise ValueError("腾讯云短信配置不完整")
            cred = credential.Credential(
                settings.TENCENT_SECRET_ID,
                settings.TENCENT_SECRET_KEY
            )
            self.client = sms_client.SmsClient(cred, "ap-guangzhou")
        else:
            raise ValueError(f"不支持的短信服务提供商: {provider}")

    def send_aliyun_sms(
        self,
        phone_number: str,
        template_code: str,
        template_params: Dict[str, str]
    ) -> tuple[bool, Optional[str]]:
        """发送阿里云短信"""
        try:
            request = SendSmsRequest.SendSmsRequest()
            request.set_PhoneNumbers(phone_number)
            request.set_SignName(settings.ALIYUN_SMS_SIGN_NAME)
            request.set_TemplateCode(template_code)
            request.set_TemplateParam(json.dumps(template_params))

            response = self.client.do_action_with_exception(request)
            result = json.loads(response)

            if result.get("Code") == "OK":
                return True, None
            else:
                return False, result.get("Message", "发送失败")

        except Exception as e:
            return False, str(e)

    def send_tencent_sms(
        self,
        phone_number: str,
        template_id: str,
        template_params: list
    ) -> tuple[bool, Optional[str]]:
        """发送腾讯云短信"""
        try:
            req = models.SendSmsRequest()
            req.SmsSdkAppId = settings.TENCENT_SMS_APP_ID
            req.SignName = settings.TENCENT_SMS_SIGN_NAME
            req.TemplateId = template_id
            req.TemplateParamSet = template_params
            req.PhoneNumberSet = [phone_number]

            resp = self.client.SendSms(req)

            if resp.SendStatusSet[0].Code == "Ok":
                return True, None
            else:
                return False, resp.SendStatusSet[0].Message

        except Exception as e:
            return False, str(e)

    def send(
        self,
        phone_number: str,
        template_code: str,
        params: Dict[str, Any]
    ) -> tuple[bool, Optional[str]]:
        """
        发送短信

        Args:
            phone_number: 手机号码
            template_code: 模板代码
            params: 模板参数

        Returns:
            (是否成功, 错误信息)
        """
        # 验���手机号格式
        if not phone_number or len(phone_number) != 11:
            return False, "手机号格式错误"

        if self.provider == "aliyun":
            return self.send_aliyun_sms(phone_number, template_code, params)
        elif self.provider == "tencent":
            # 腾讯云使用列表形式的参数
            param_list = [str(v) for v in params.values()]
            return self.send_tencent_sms(phone_number, template_code, param_list)
        else:
            return False, f"不支持的提供商: {self.provider}"
