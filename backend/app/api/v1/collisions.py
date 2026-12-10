from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import func, desc
from typing import List
from datetime import datetime, timedelta
from ...core.database import get_db
from ...core.security import get_current_active_user
from ...models.collision import Collision, CollisionSeverity, CollisionStatus
from ...models.user import User
from pydantic import BaseModel

router = APIRouter()


class CollisionResponse(BaseModel):
    id: int
    severity: str
    reason: str | None
    status: str
    collision_time: datetime
    location: str | None
    confidence_score: float | None
    driver_id: int | None
    forklift_id: int
    video_id: int

    class Config:
        from_attributes = True


class CollisionStatistics(BaseModel):
    total_collisions: int
    today_collisions: int
    this_week_collisions: int
    this_month_collisions: int
    by_severity: dict
    by_reason: dict


@router.get("/", response_model=List[CollisionResponse])
async def list_collisions(
    skip: int = 0,
    limit: int = 20,
    severity: CollisionSeverity | None = None,
    status: CollisionStatus | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """获取碰撞事件列表"""
    query = db.query(Collision)

    # 筛选条件
    if severity:
        query = query.filter(Collision.severity == severity)
    if status:
        query = query.filter(Collision.status == status)
    if start_date:
        query = query.filter(Collision.collision_time >= start_date)
    if end_date:
        query = query.filter(Collision.collision_time <= end_date)

    # 司机只能看自己的碰撞记录
    if current_user.role == "driver":
        query = query.filter(Collision.driver_id == current_user.id)

    collisions = query.order_by(desc(Collision.collision_time)).offset(skip).limit(limit).all()
    return collisions


@router.get("/{collision_id}", response_model=CollisionResponse)
async def get_collision(
    collision_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """获取碰撞事件详情"""
    collision = db.query(Collision).filter(Collision.id == collision_id).first()
    if not collision:
        raise HTTPException(status_code=404, detail="碰撞事件不存在")

    # 司机只能查看自己的碰撞记录
    if current_user.role == "driver" and collision.driver_id != current_user.id:
        raise HTTPException(status_code=403, detail="无权访问此碰撞记录")

    return collision


@router.get("/statistics/summary", response_model=CollisionStatistics)
async def get_collision_statistics(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """获取碰撞统计数据"""
    now = datetime.utcnow()
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    week_start = today_start - timedelta(days=now.weekday())
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

    query = db.query(Collision)

    # 司机只看自己的统计
    if current_user.role == "driver":
        query = query.filter(Collision.driver_id == current_user.id)

    total = query.count()
    today = query.filter(Collision.collision_time >= today_start).count()
    this_week = query.filter(Collision.collision_time >= week_start).count()
    this_month = query.filter(Collision.collision_time >= month_start).count()

    # 按严重程度统计
    severity_stats = db.query(
        Collision.severity,
        func.count(Collision.id)
    ).group_by(Collision.severity).all()

    # 按原因统计
    reason_stats = db.query(
        Collision.reason,
        func.count(Collision.id)
    ).filter(Collision.reason.isnot(None)).group_by(Collision.reason).all()

    return {
        "total_collisions": total,
        "today_collisions": today,
        "this_week_collisions": this_week,
        "this_month_collisions": this_month,
        "by_severity": {str(s): c for s, c in severity_stats},
        "by_reason": {str(r): c for r, c in reason_stats},
    }


class CollisionUpdate(BaseModel):
    status: CollisionStatus | None = None
    notes: str | None = None
    resolution_notes: str | None = None


@router.put("/{collision_id}", response_model=CollisionResponse)
async def update_collision(
    collision_id: int,
    update_data: CollisionUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """更新碰撞事件"""
    collision = db.query(Collision).filter(Collision.id == collision_id).first()
    if not collision:
        raise HTTPException(status_code=404, detail="碰撞事件不存在")

    # 只有主管和管理员可以更新
    if current_user.role not in ["supervisor", "admin"]:
        raise HTTPException(status_code=403, detail="权限不足")

    if update_data.status:
        collision.status = update_data.status
    if update_data.notes:
        collision.notes = update_data.notes
    if update_data.resolution_notes:
        collision.resolution_notes = update_data.resolution_notes

    collision.reviewed_by = current_user.id
    collision.reviewed_at = datetime.utcnow()

    db.commit()
    db.refresh(collision)

    return collision
