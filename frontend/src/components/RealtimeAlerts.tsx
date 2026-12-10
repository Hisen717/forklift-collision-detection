import { Alert, List, Badge, Tag, Button, Space } from 'antd'
import { BellOutlined } from '@ant-design/icons'
import { useCollisionStore } from '../stores/collisionStore'
import dayjs from 'dayjs'

interface RealtimeAlertsProps {
  onViewDetail?: (collisionId: string) => void
}

export default function RealtimeAlerts({ onViewDetail }: RealtimeAlertsProps) {
  const { realtimeAlerts, removeRealtimeAlert, clearRealtimeAlerts } = useCollisionStore()

  const severityColorMap = {
    low: 'success',
    medium: 'warning',
    high: 'error',
    critical: 'error',
  }

  const severityLabelMap = {
    low: '轻微',
    medium: '中等',
    high: '严重',
    critical: '危急',
  }

  if (realtimeAlerts.length === 0) {
    return null
  }

  return (
    <div style={{ marginBottom: 16 }}>
      <Space direction="vertical" style={{ width: '100%' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <h3>
            <Badge count={realtimeAlerts.length}>
              <BellOutlined style={{ fontSize: 20, marginRight: 8 }} />
              实时报警
            </Badge>
          </h3>
          {realtimeAlerts.length > 0 && (
            <Button size="small" onClick={clearRealtimeAlerts}>
              清除全部
            </Button>
          )}
        </div>
        <List
          dataSource={realtimeAlerts}
          renderItem={(alert) => (
            <Alert
              key={alert.id}
              message={
                <Space>
                  <Tag color={severityColorMap[alert.severity]}>
                    {severityLabelMap[alert.severity]}
                  </Tag>
                  <span>叉车 {alert.forklift_id} 发生碰撞</span>
                </Space>
              }
              description={
                <div>
                  <div>位置: {alert.location}</div>
                  <div>时间: {dayjs(alert.timestamp).format('HH:mm:ss')}</div>
                  {alert.reason && <div>原因: {alert.reason}</div>}
                </div>
              }
              type={severityColorMap[alert.severity] as any}
              showIcon
              closable
              onClose={() => removeRealtimeAlert(alert.id)}
              action={
                onViewDetail && (
                  <Button size="small" onClick={() => onViewDetail(alert.id)}>
                    查看详情
                  </Button>
                )
              }
              style={{ marginBottom: 8 }}
            />
          )}
        />
      </Space>
    </div>
  )
}
