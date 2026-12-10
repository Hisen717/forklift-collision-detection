import { Timeline, Card, Tag, Button, Space } from 'antd'
import { PlayCircleOutlined, ClockCircleOutlined } from '@ant-design/icons'
import dayjs from 'dayjs'

interface CollisionEvent {
  id: string
  timestamp: string
  severity: 'low' | 'medium' | 'high' | 'critical'
  location: string
  driver_name?: string
  forklift_id: string
  video_url?: string
  description?: string
}

interface CollisionTimelineProps {
  events: CollisionEvent[]
  onPlayVideo?: (videoUrl: string) => void
}

export default function CollisionTimeline({ events, onPlayVideo }: CollisionTimelineProps) {
  const severityColorMap = {
    low: 'green',
    medium: 'orange',
    high: 'red',
    critical: 'purple',
  }

  const severityLabelMap = {
    low: '轻微',
    medium: '中等',
    high: '严重',
    critical: '危急',
  }

  return (
    <Card title="碰撞事件时间轴" extra={<ClockCircleOutlined />}>
      <Timeline mode="left">
        {events.map((event) => (
          <Timeline.Item
            key={event.id}
            color={severityColorMap[event.severity]}
            label={dayjs(event.timestamp).format('YYYY-MM-DD HH:mm:ss')}
          >
            <Card size="small" style={{ marginBottom: 8 }}>
              <Space direction="vertical" style={{ width: '100%' }}>
                <div>
                  <Tag color={severityColorMap[event.severity]}>
                    {severityLabelMap[event.severity]}
                  </Tag>
                  <span style={{ marginLeft: 8 }}>
                    叉车: {event.forklift_id}
                  </span>
                  {event.driver_name && (
                    <span style={{ marginLeft: 8 }}>
                      司机: {event.driver_name}
                    </span>
                  )}
                </div>
                <div>位置: {event.location}</div>
                {event.description && <div>{event.description}</div>}
                {event.video_url && (
                  <Button
                    type="link"
                    icon={<PlayCircleOutlined />}
                    onClick={() => onPlayVideo?.(event.video_url!)}
                  >
                    查看视频
                  </Button>
                )}
              </Space>
            </Card>
          </Timeline.Item>
        ))}
      </Timeline>
    </Card>
  )
}
