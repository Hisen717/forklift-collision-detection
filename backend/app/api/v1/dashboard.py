from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import func, desc
from datetime import datetime, timedelta
from ...core.database import get_db
from ...core.security import get_current_active_user
from ...models.user import User
from ...models.collision import Collision, CollisionSeverity
from ...models.forklift import Forklift
from pydantic import BaseModel
from typing import List

router = APIRouter()


class SupervisorDashboard(BaseModel):
    """主管仪表盘数据"""
    online_forklifts: int
    total_forklifts: int
    today_collisions: int
    this_week_collisions: int
    recent_collisions: List[dict]
    collision_trend: List[dict]
    top_risk_drivers: List[dict]
    collision_by_severity: dict


class DriverDashboard(BaseModel):
    """司机仪表盘数据"""
    safety_score: int
    total_collisions: int
    this_month_collisions: int
    safe_driving_days: int
    recent_collisions: List[dict]
    safety_rank: int
    total_drivers: int
    improvement_suggestions: List[str]


@router.get("/supervisor", response_model=SupervisorDashboard)
async def get_supervisor_dashboard(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """获取主管仪表盘数据"""
    if current_user.role not in ["supervisor", "admin"]:
        from fastapi import HTTPException
        raise HTTPException(status_code=403, detail="权限不足")

    now = datetime.utcnow()
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    week_start = today_start - timedelta(days=now.weekday())

    # 叉车统计
    total_forklifts = db.query(Forklift).count()
    online_forklifts = db.query(Forklift).filter(Forklift.is_online == True).count()

    # 碰撞统计
    today_collisions = db.query(Collision).filter(
        Collision.collision_time >= today_start
    ).count()

    this_week_collisions = db.query(Collision).filter(
        Collision.collision_time >= week_start
    ).count()

    # 最近碰撞
    recent_collisions_query = db.query(Collision).order_by(
        desc(Collision.collision_time)
    ).limit(10).all()

    recent_collisions = [
        {
            "id": c.id,
            "severity": c.severity,
            "time": c.collision_time.isoformat(),
            "location": c.location,
            "driver_id": c.driver_id,
        }
        for c in recent_collisions_query
    ]

    # 碰撞趋势（最近7天）
    collision_trend = []
    for i in range(7):
        day = today_start - timedelta(days=6-i)
        day_end = day + timedelta(days=1)
        count = db.query(Collision).filter(
            Collision.collision_time >= day,
            Collision.collision_time < day_end
        ).count()
        collision_trend.append({
            "date": day.strftime("%Y-%m-%d"),
            "count": count
        })

    # 高风险司机
    top_risk_drivers_query = db.query(
        User.id,
        User.full_name,
        User.safety_score,
        func.count(Collision.id).label("collision_count")
    ).join(Collision, User.id == Collision.driver_id).filter(
        Collision.collision_time >= week_start
    ).group_by(User.id).order_by(desc("collision_count")).limit(5).all()

    top_risk_drivers = [
        {
            "driver_id": d.id,
            "name": d.full_name,
            "safety_score": d.safety_score,
            "collision_count": d.collision_count
        }
        for d in top_risk_drivers_query
    ]

    # 按严重程度统计
    severity_stats = db.query(
        Collision.severity,
        func.count(Collision.id)
    ).group_by(Collision.severity).all()

    collision_by_severity = {str(s): c for s, c in severity_stats}

    return {
        "online_forklifts": online_forklifts,
        "total_forklifts": total_forklifts,
        "today_collisions": today_collisions,
        "this_week_collisions": this_week_collisions,
        "recent_collisions": recent_collisions,
        "collision_trend": collision_trend,
        "top_risk_drivers": top_risk_drivers,
        "collision_by_severity": collision_by_severity,
    }


@router.get("/driver/{driver_id}", response_model=DriverDashboard)
async def get_driver_dashboard(
    driver_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """获取司机仪表盘数据"""
    # 司机只能查看自己的数据
    if current_user.role == "driver" and current_user.id != driver_id:
        from fastapi import HTTPException
        raise HTTPException(status_code=403, detail="权限不足")

    driver = db.query(User).filter(User.id == driver_id).first()
    if not driver:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="司机不存在")

    now = datetime.utcnow()
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

    # 碰撞统计
    total_collisions = db.query(Collision).filter(
        Collision.driver_id == driver_id
    ).count()

    this_month_collisions = db.query(Collision).filter(
        Collision.driver_id == driver_id,
        Collision.collision_time >= month_start
    ).count()

    # 安全驾驶天数（最后一次碰撞至今）
    last_collision = db.query(Collision).filter(
        Collision.driver_id == driver_id
    ).order_by(desc(Collision.collision_time)).first()

    if last_collision:
        safe_driving_days = (now - last_collision.collision_time).days
    else:
        safe_driving_days = 365  # 默认值

    # 最近碰撞
    recent_collisions_query = db.query(Collision).filter(
        Collision.driver_id == driver_id
    ).order_by(desc(Collision.collision_time)).limit(5).all()

    recent_collisions = [
        {
            "id": c.id,
            "severity": c.severity,
            "reason": c.reason,
            "time": c.collision_time.isoformat(),
            "location": c.location,
        }
        for c in recent_collisions_query
    ]

    # 安全排名
    all_drivers = db.query(User).filter(User.role == "driver").order_by(
        desc(User.safety_score)
    ).all()

    safety_rank = next((i+1 for i, d in enumerate(all_drivers) if d.id == driver_id), 0)
    total_drivers = len(all_drivers)

    # 改进建议（基于碰撞原因）
    improvement_suggestions = [
        "保持安全车速，注意周围环境",
        "定期检查盲区，使用后视镜",
        "避免分心驾驶，专注操作",
    ]

    return {
        "safety_score": driver.safety_score or 100,
        "total_collisions": total_collisions,
        "this_month_collisions": this_month_collisions,
        "safe_driving_days": safe_driving_days,
        "recent_collisions": recent_collisions,
        "safety_rank": safety_rank,
        "total_drivers": total_drivers,
        "improvement_suggestions": improvement_suggestions,
    }
