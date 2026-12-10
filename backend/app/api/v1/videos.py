from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, status, Form, BackgroundTasks
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from typing import List, Optional
from ...core.database import get_db
from ...core.security import get_current_active_user
from ...models.video import Video, VideoStatus, VideoSource
from ...models.user import User
from ...services.storage_service import storage_service
from ...services.cache_service import cache_service
from pydantic import BaseModel
from datetime import datetime
import logging

logger = logging.getLogger(__name__)
router = APIRouter()


class VideoResponse(BaseModel):
    id: int
    filename: str
    file_size: int | None
    duration: float | None
    status: str
    has_collision: bool
    collision_count: int
    uploaded_at: datetime

    class Config:
        from_attributes = True


class VideoUploadResponse(BaseModel):
    id: int
    filename: str
    status: str
    message: str


class ChunkUploadRequest(BaseModel):
    upload_id: str
    chunk_index: int
    total_chunks: int


class ChunkUploadResponse(BaseModel):
    chunk_index: int
    etag: str
    message: str


class InitiateUploadResponse(BaseModel):
    upload_id: str
    video_id: int
    message: str


@router.post("/upload/initiate", response_model=InitiateUploadResponse)
async def initiate_upload(
    filename: str = Form(...),
    file_size: int = Form(...),
    camera_id: Optional[int] = Form(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """初始化分片上传"""
    # 验证文件类型
    if not filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        raise HTTPException(status_code=400, detail="不支持的视频格式")

    # 验证文件大小
    max_size = 500 * 1024 * 1024  # 500MB
    if file_size > max_size:
        raise HTTPException(status_code=400, detail=f"文件大小超过限制（最大{max_size // 1024 // 1024}MB）")

    # 生成存储路径
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    object_name = f"videos/{current_user.id}/{timestamp}_{filename}"

    # 初始化MinIO分片上传
    upload_id = await storage_service.initiate_multipart_upload(object_name)

    # 创建数据库记录
    new_video = Video(
        filename=filename,
        original_filename=filename,
        storage_path=object_name,
        file_size=file_size,
        source=VideoSource.UPLOAD,
        camera_id=camera_id,
        status=VideoStatus.UPLOADING,
    )

    db.add(new_video)
    db.commit()
    db.refresh(new_video)

    logger.info(f"初始化视频上传: video_id={new_video.id}, upload_id={upload_id}")

    return {
        "upload_id": upload_id,
        "video_id": new_video.id,
        "message": "上传初始化成功"
    }


@router.post("/upload/chunk", response_model=ChunkUploadResponse)
async def upload_chunk(
    video_id: int = Form(...),
    upload_id: str = Form(...),
    chunk_index: int = Form(...),
    chunk: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """上传视频分片"""
    # 获取视频记录
    video = db.query(Video).filter(Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="视频不存在")

    # 读取分片数据
    chunk_data = await chunk.read()

    # 上传分片到MinIO
    etag = await storage_service.upload_chunk(
        chunk_data,
        video.storage_path,
        chunk_index,
        upload_id
    )

    logger.info(f"上传分片: video_id={video_id}, chunk={chunk_index}, etag={etag}")

    return {
        "chunk_index": chunk_index,
        "etag": etag,
        "message": "分片上传成功"
    }


@router.post("/upload/complete", response_model=VideoUploadResponse)
async def complete_upload(
    video_id: int = Form(...),
    upload_id: str = Form(...),
    parts: str = Form(...),  # JSON字符串: [{"part_number": 1, "etag": "xxx"}, ...]
    background_tasks: BackgroundTasks = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """完成分片上传"""
    import json

    # 获取视频记录
    video = db.query(Video).filter(Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="视频不存在")

    # 解析分片信息
    try:
        parts_list = json.loads(parts)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="无效的分片信息")

    # 完成MinIO分片上传
    storage_path = await storage_service.complete_multipart_upload(
        video.storage_path,
        upload_id,
        parts_list
    )

    # 更新视频状态
    video.status = VideoStatus.PROCESSING
    video.uploaded_at = datetime.now()
    db.commit()

    # 触发异步视频处理任务
    from ...services.video_processor import analyze_video_task, extract_video_metadata, generate_video_thumbnail

    # 提交视频分析任务到Celery队列
    analyze_video_task.delay(video.id)

    # 提交元数据提取任务
    extract_video_metadata.delay(video.id)

    # 提交缩略图生成任务
    generate_video_thumbnail.delay(video.id)

    logger.info(f"完成视频上传: video_id={video_id}")

    return {
        "id": video.id,
        "filename": video.filename,
        "status": video.status,
        "message": "视频上传成功，正在处理中"
    }


@router.post("/upload", response_model=VideoUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_video(
    file: UploadFile = File(...),
    camera_id: Optional[int] = None,
    background_tasks: BackgroundTasks = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """上传视频文件（小文件直接上传）"""
    # 验证文件类型
    if not file.filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        raise HTTPException(status_code=400, detail="不支持的视频格式")

    # 生成存储路径
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    object_name = f"videos/{current_user.id}/{timestamp}_{file.filename}"

    # 创建数据库记录
    new_video = Video(
        filename=file.filename,
        original_filename=file.filename,
        storage_path=object_name,
        source=VideoSource.UPLOAD,
        camera_id=camera_id,
        status=VideoStatus.UPLOADING,
    )

    db.add(new_video)
    db.commit()
    db.refresh(new_video)

    try:
        # 上传到MinIO
        await storage_service.upload_file(
            file.file,
            object_name,
            content_type=file.content_type or "video/mp4"
        )

        # 更新状态
        new_video.status = VideoStatus.PROCESSING
        new_video.uploaded_at = datetime.now()
        db.commit()

        # 触发异步视频处理任务
        from ...services.video_processor import analyze_video_task, extract_video_metadata, generate_video_thumbnail

        # 提交视频分析任务到Celery队列
        analyze_video_task.delay(new_video.id)

        # 提交元数据提取任务
        extract_video_metadata.delay(new_video.id)

        # 提交缩略图生成任务
        generate_video_thumbnail.delay(new_video.id)

        logger.info(f"视频上传成功: video_id={new_video.id}")

    except Exception as e:
        new_video.status = VideoStatus.FAILED
        new_video.error_message = str(e)
        db.commit()
        logger.error(f"视频上传失败: {e}")
        raise HTTPException(status_code=500, detail="视频上传失败")

    return {
        "id": new_video.id,
        "filename": new_video.filename,
        "status": new_video.status,
        "message": "视频上传成功，正在处理中"
    }


@router.get("/", response_model=List[VideoResponse])
async def list_videos(
    skip: int = 0,
    limit: int = 20,
    status_filter: Optional[str] = None,
    camera_id: Optional[int] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """获取视频列表（支持过滤）"""
    query = db.query(Video)

    # 状态过滤
    if status_filter:
        query = query.filter(Video.status == status_filter)

    # 摄像头过滤
    if camera_id:
        query = query.filter(Video.camera_id == camera_id)

    # 排序和分页
    videos = query.order_by(Video.uploaded_at.desc()).offset(skip).limit(limit).all()
    return videos


@router.get("/{video_id}", response_model=VideoResponse)
async def get_video(
    video_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """获取视频详情（带缓存）"""
    # 尝试从缓存获取
    cached = await cache_service.get_video_info(video_id)
    if cached:
        return cached

    # 从数据库查询
    video = db.query(Video).filter(Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="视频不存在")

    # 转换为字典并缓存
    video_dict = {
        "id": video.id,
        "filename": video.filename,
        "file_size": video.file_size,
        "duration": video.duration,
        "status": video.status,
        "has_collision": video.has_collision,
        "collision_count": video.collision_count,
        "uploaded_at": video.uploaded_at.isoformat() if video.uploaded_at else None
    }
    await cache_service.cache_video_info(video_id, video_dict)

    return video


@router.get("/{video_id}/stream")
async def stream_video(
    video_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """流式传输视频"""
    # 获取视频记录
    video = db.query(Video).filter(Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="视频不存在")

    if video.status != VideoStatus.COMPLETED:
        raise HTTPException(status_code=400, detail="视频尚未处理完成")

    try:
        # 从MinIO获取文件流
        file_stream = await storage_service.get_file_stream(video.storage_path)

        # 返回流式响应
        return StreamingResponse(
            file_stream,
            media_type="video/mp4",
            headers={
                "Content-Disposition": f'inline; filename="{video.filename}"',
                "Accept-Ranges": "bytes"
            }
        )
    except Exception as e:
        logger.error(f"流式传输失败: {e}")
        raise HTTPException(status_code=500, detail="视频流式传输失败")


@router.get("/{video_id}/download")
async def download_video(
    video_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """下载视频（预签名URL）"""
    # 获取视频记录
    video = db.query(Video).filter(Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="视频不存在")

    try:
        # 生成预签名URL（1小时有效）
        from datetime import timedelta
        url = await storage_service.get_presigned_url(
            video.storage_path,
            expires=timedelta(hours=1)
        )

        return {
            "download_url": url,
            "expires_in": 3600,
            "filename": video.filename
        }
    except Exception as e:
        logger.error(f"生成下载链接失败: {e}")
        raise HTTPException(status_code=500, detail="生成下载链接失败")


@router.delete("/{video_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_video(
    video_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """删除视频"""
    video = db.query(Video).filter(Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="视频不存在")

    try:
        # 删除MinIO中的文件
        await storage_service.delete_file(video.storage_path)

        # 删除缓存
        await cache_service.delete(f"video:{video_id}")

        # 删除数据库记录
        db.delete(video)
        db.commit()

        logger.info(f"视频删除成功: video_id={video_id}")
        return None

    except Exception as e:
        logger.error(f"视频删除失败: {e}")
        raise HTTPException(status_code=500, detail="视频删除失败")
