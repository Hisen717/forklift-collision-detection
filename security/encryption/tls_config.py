"""
TLS/SSL配置模块
用于视频数据加密传输
"""
import ssl
from pathlib import Path
from typing import Optional


class TLSConfig:
    """TLS配置管理"""

    @staticmethod
    def create_ssl_context(
        certfile: str,
        keyfile: str,
        cafile: Optional[str] = None,
        verify_mode: ssl.VerifyMode = ssl.CERT_REQUIRED
    ) -> ssl.SSLContext:
        """
        创建SSL上下文
        :param certfile: 证书文件路径
        :param keyfile: 私钥文件路径
        :param cafile: CA证书文件路径
        :param verify_mode: 验证模式
        :return: SSL上下文
        """
        context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        context.load_cert_chain(certfile=certfile, keyfile=keyfile)

        if cafile:
            context.load_verify_locations(cafile=cafile)

        context.verify_mode = verify_mode
        context.minimum_version = ssl.TLSVersion.TLSv1_3  # 强制使用TLS 1.3

        # 推荐的加密套件
        context.set_ciphers('ECDHE+AESGCM:ECDHE+CHACHA20:DHE+AESGCM:DHE+CHACHA20:!aNULL:!MD5:!DSS')

        return context

    @staticmethod
    def create_client_context(
        cafile: Optional[str] = None,
        verify_mode: ssl.VerifyMode = ssl.CERT_REQUIRED
    ) -> ssl.SSLContext:
        """
        创建客户端SSL上下文
        :param cafile: CA证书文件路径
        :param verify_mode: 验证模式
        :return: SSL上下文
        """
        context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)

        if cafile:
            context.load_verify_locations(cafile=cafile)

        context.verify_mode = verify_mode
        context.minimum_version = ssl.TLSVersion.TLSv1_3

        return context

    @staticmethod
    def generate_self_signed_cert(
        output_dir: str,
        domain: str = "localhost",
        days: int = 365
    ):
        """
        生成自签名证书（仅用于开发环境）
        :param output_dir: 输出目录
        :param domain: 域名
        :param days: 有效期（天）
        """
        from cryptography import x509
        from cryptography.x509.oid import NameOID
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.hazmat.primitives import serialization
        import datetime

        # 生成私钥
        private_key = rsa.generate_private_key(
            public_exponent=65537,
            key_size=2048,
        )

        # 生成证书
        subject = issuer = x509.Name([
            x509.NameAttribute(NameOID.COUNTRY_NAME, "CN"),
            x509.NameAttribute(NameOID.STATE_OR_PROVINCE_NAME, "Beijing"),
            x509.NameAttribute(NameOID.LOCALITY_NAME, "Beijing"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Forklift Safety"),
            x509.NameAttribute(NameOID.COMMON_NAME, domain),
        ])

        cert = x509.CertificateBuilder().subject_name(
            subject
        ).issuer_name(
            issuer
        ).public_key(
            private_key.public_key()
        ).serial_number(
            x509.random_serial_number()
        ).not_valid_before(
            datetime.datetime.utcnow()
        ).not_valid_after(
            datetime.datetime.utcnow() + datetime.timedelta(days=days)
        ).add_extension(
            x509.SubjectAlternativeName([
                x509.DNSName(domain),
            ]),
            critical=False,
        ).sign(private_key, hashes.SHA256())

        # 保存私钥
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        with open(output_path / "key.pem", "wb") as f:
            f.write(private_key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption()
            ))

        # 保存证书
        with open(output_path / "cert.pem", "wb") as f:
            f.write(cert.public_bytes(serialization.Encoding.PEM))

        print(f"证书已生成: {output_path}")
