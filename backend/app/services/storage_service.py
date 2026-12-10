"""视频存储服务 - MinIO/S3集成"""
from minio import Minio
from minio.error import S3Error
from typing import BinaryIO, Optional
import io
from datetime import timedelta
from ..core.config import settings
import logging

logger = logging.getLogger(__name__)


class StorageService:
    """MinIO/S3存储服务"""

    def __init__(self):
        """初始化MinIO客户端"""
        self.client = Minio(
            settings.MINIO_ENDPOINT,
            access_key=settings.MINIO_ACCESS_KEY,
            secret_key=settings.MINIO_SECRET_KEY,
            secure=settings.MINIO_SECURE
        )
        self.bucket_name = settings.MINIO_BUCKET_NAME
        self._ensure_bucket_exists()

    def _ensure_bucket_exists(self):
        """确保存储桶存在"""
        try:
            if not self.client.bucket_exists(self.bucket_name):
                self.client.make_bucket(self.bucket_name)
                logger.info(f"创建存储桶: {self.bucket_name}")
        except S3Error as e:
            logger.error(f"检查/创建存储桶失败: {e}")
            raise

    async def upload_file(
        self,
        file_data: BinaryIO,
        object_name: str,
        content_type: str = "video/mp4",
        metadata: Optional[dict] = None
    ) -> str:
        """
        上传文件到MinIO

        Args:
            file_data: 文件数据流
            object_name: 对象名称（路径）
            content_type: 内容类型
            metadata: 元数据

        Returns:
            存储路径
        """
        try:
            # 获取文件大小
            file_data.seek(0, 2)
            file_size = file_data.tell()
            file_data.seek(0)

            # 上传文件
            self.client.put_object(
                self.bucket_name,
                object_name,
                file_data,
                length=file_size,
                content_type=content_type,
                metadata=metadata or {}
            )

            logger.info(f"文件上传成功: {object_name}")
            return f"{self.bucket_name}/{object_name}"

        except S3Error as e:
            logger.error(f"文件上传失败: {e}")
            raise

    async def upload_chunk(
        self,
        chunk_data: bytes,
        object_name: str,
        chunk_index: int,
        upload_id: str
    ) -> str:
        """
        上传文件分片

        Args:
            chunk_data: 分片数据
            object_name: 对象名称
            chunk_index: 分片索引
            upload_id: 上传ID

        Returns:
            ETag
        """
        try:
            # MinIO分片上传
            part = self.client._upload_part(
                self.bucket_name,
                object_name,
                upload_id,
                chunk_index,
                io.BytesIO(chunk_data),
                len(chunk_data)
            )
            return part.etag
        except S3Error as e:
            logger.error(f"分片上传失败: {e}")
            raise

    async def initiate_multipart_upload(self, object_name: str) -> str:
        """
        初始化分片上传

        Args:
            object_name: 对象名称

        Returns:
            上传ID
        """
        try:
            upload_id = self.client._create_multipart_upload(
                self.bucket_name,
                object_name,
                {}
            )
            return upload_id
        except S3Error as e:
            logger.error(f"初始化分片上传失败: {e}")
            raise

    async def complete_multipart_upload(
        self,
        object_name: str,
        upload_id: str,
        parts: list
    ) -> str:
        """
        完成分片上传

        Args:
            object_name: 对象名称
            upload_id: 上传ID
            parts: 分片列表

        Returns:
            存储路径
        """
        try:
            self.client._complete_multipart_upload(
                self.bucket_name,
                object_name,
                upload_id,
                parts
            )
            return f"{self.bucket_name}/{object_name}"
        except S3Error as e:
            logger.error(f"完成分片上传失败: {e}")
            raise

    async def get_file(self, object_name: str) -> bytes:
        """
        获取文件

        Args:
            object_name: 对象名称

        Returns:
            文件数据
        """
        try:
            response = self.client.get_object(self.bucket_name, object_name)
            data = response.read()
            response.close()
            response.release_conn()
            return data
        except S3Error as e:
            logger.error(f"获取文件失败: {e}")
            raise

    async def get_file_stream(self, object_name: str):
        """
        获取文件流（用于流式传输）

        Args:
            object_name: 对象名称

        Returns:
            文件流
        """
        try:
            response = self.client.get_object(self.bucket_name, object_name)
            return response
        except S3Error as e:
            logger.error(f"获取文件流失败: {e}")
            raise

    async def delete_file(self, object_name: str) -> bool:
        """
        删除文件

        Args:
            object_name: 对象名称

        Returns:
            是否成功
        """
        try:
            self.client.remove_object(self.bucket_name, object_name)
            logger.info(f"文件删除成功: {object_name}")
            return True
        except S3Error as e:
            logger.error(f"文件删除失败: {e}")
            return False

    async def get_presigned_url(
        self,
        object_name: str,
        expires: timedelta = timedelta(hours=1)
    ) -> str:
        """
        获取预签名URL（用于临时访问）

        Args:
            object_name: 对象名称
            expires: 过期时间

        Returns:
            预签名URL
        """
        try:
            url = self.client.presigned_get_object(
                self.bucket_name,
                object_name,
                expires=expires
            )
            return url
        except S3Error as e:
            logger.error(f"生成预签名URL失败: {e}")
            raise

    async def get_file_info(self, object_name: str) -> dict:
        """
        获取文件信息

        Args:
            object_name: 对象名称

        Returns:
            文件信息
        """
        try:
            stat = self.client.stat_object(self.bucket_name, object_name)
            return {
                "size": stat.size,
                "etag": stat.etag,
                "content_type": stat.content_type,
                "last_modified": stat.last_modified,
                "metadata": stat.metadata
            }
        except S3Error as e:
            logger.error(f"获取文件信息失败: {e}")
            raise


# 全局存储服务实例
storage_service = StorageService()
