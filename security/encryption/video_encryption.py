"""
视频数据加密模块
支持AES-256加密和解密视频流/文件
"""
import os
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import padding
import base64


class VideoEncryption:
    """视频加密工具类"""

    def __init__(self, key: bytes = None):
        """
        初始化加密器
        :param key: 32字节的AES-256密钥，如果为None则生成新密钥
        """
        self.key = key if key else os.urandom(32)  # AES-256需要32字节密钥
        self.backend = default_backend()

    def encrypt_chunk(self, data: bytes) -> tuple[bytes, bytes]:
        """
        加密视频数据块
        :param data: 原始视频数据
        :return: (加密数据, IV向量)
        """
        # 生成随机IV
        iv = os.urandom(16)

        # 创建加密器
        cipher = Cipher(
            algorithms.AES(self.key),
            modes.CBC(iv),
            backend=self.backend
        )
        encryptor = cipher.encryptor()

        # 填充数据到AES块大小
        padder = padding.PKCS7(128).padder()
        padded_data = padder.update(data) + padder.finalize()

        # 加密
        encrypted_data = encryptor.update(padded_data) + encryptor.finalize()

        return encrypted_data, iv

    def decrypt_chunk(self, encrypted_data: bytes, iv: bytes) -> bytes:
        """
        解密视频数据块
        :param encrypted_data: 加密的数据
        :param iv: IV向量
        :return: 解密后的原始数据
        """
        # 创建解密器
        cipher = Cipher(
            algorithms.AES(self.key),
            modes.CBC(iv),
            backend=self.backend
        )
        decryptor = cipher.decryptor()

        # 解密
        decrypted_padded = decryptor.update(encrypted_data) + decryptor.finalize()

        # 去除填充
        unpadder = padding.PKCS7(128).unpadder()
        data = unpadder.update(decrypted_padded) + unpadder.finalize()

        return data

    def encrypt_file(self, input_path: str, output_path: str) -> str:
        """
        加密整个视频文件
        :param input_path: 输入文件路径
        :param output_path: 输出加密文件路径
        :return: Base64编码的IV
        """
        with open(input_path, 'rb') as f_in:
            data = f_in.read()

        encrypted_data, iv = self.encrypt_chunk(data)

        with open(output_path, 'wb') as f_out:
            f_out.write(encrypted_data)

        return base64.b64encode(iv).decode('utf-8')

    def decrypt_file(self, input_path: str, output_path: str, iv_b64: str):
        """
        解密整个视频文件
        :param input_path: 加密文件路径
        :param output_path: 输出解密文件路径
        :param iv_b64: Base64编码的IV
        """
        iv = base64.b64decode(iv_b64)

        with open(input_path, 'rb') as f_in:
            encrypted_data = f_in.read()

        decrypted_data = self.decrypt_chunk(encrypted_data, iv)

        with open(output_path, 'wb') as f_out:
            f_out.write(decrypted_data)

    @staticmethod
    def generate_key() -> str:
        """生成新的AES-256密钥并返回Base64编码"""
        key = os.urandom(32)
        return base64.b64encode(key).decode('utf-8')

    @staticmethod
    def load_key(key_b64: str) -> bytes:
        """从Base64字符串加载密钥"""
        return base64.b64decode(key_b64)
