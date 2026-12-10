import { Table, Tag, Badge, Card, Space, Button } from 'antd'
import { CarOutlined, UserOutlined, EnvironmentOutlined } from '@ant-design/icons'
import type { ColumnsType } from 'antd/es/table'

interface Forklift {
  id: string
  license_plate: string
  driver_name?: string
  driver_id?: string
  status: 'online' | 'offline' | 'maintenance' | 'alarm'
  location?: string
  last_seen?: string
  battery_level?: number
  today_collisions: number
}

interface FleetManagementProps {
  forklifts: Forklift[]
  loading?: boolean
  onViewDetail?: (forkliftId: string) => void
}

export default function FleetManagement({ forklifts, loading, onViewDetail }: FleetManagementProps) {
  const statusColorMap = {
    online: 'success',
    offline: 'default',
    maintenance: 'warning',
    alarm: 'error',
  }

  const statusLabelMap = {
    online: '在线',
    offline: '离线',
    maintenance: '维护中',
    alarm: '报警',
  }

  const columns: ColumnsType<Forklift> = [
    {
      title: '车牌号',
      dataIndex: 'license_plate',
      key: 'license_plate',
      render: (text) => (
        <Space>
          <CarOutlined />
          {text}
        </Space>
      ),
    },
    {
      title: '状态',
      dataIndex: 'status',
      key: 'status',
      render: (status: Forklift['status']) => (
        <Badge status={statusColorMap[status] as any} text={statusLabelMap[status]} />
      ),
    },
    {
      title: '司机',
      dataIndex: 'driver_name',
      key: 'driver_name',
      render: (name) => name ? (
        <Space>
          <UserOutlined />
          {name}
        </Space>
      ) : '-',
    },
    {
      title: '位置',
      dataIndex: 'location',
      key: 'location',
      render: (location) => location ? (
        <Space>
          <EnvironmentOutlined />
          {location}
        </Space>
      ) : '-',
    },
    {
      title: '电量',
      dataIndex: 'battery_level',
      key: 'battery_level',
      render: (level) => level !== undefined ? `${level}%` : '-',
    },
    {
      title: '今日碰撞',
      dataIndex: 'today_collisions',
      key: 'today_collisions',
      render: (count) => (
        <Tag color={count > 0 ? 'red' : 'green'}>{count}</Tag>
      ),
    },
    {
      title: '操作',
      key: 'action',
      render: (_, record) => (
        <Button type="link" size="small" onClick={() => onViewDetail?.(record.id)}>
          详情
        </Button>
      ),
    },
  ]

  const summary = {
    total: forklifts.length,
    online: forklifts.filter(f => f.status === 'online').length,
    alarm: forklifts.filter(f => f.status === 'alarm').length,
  }

  return (
    <Card
      title="车队管理"
      extra={
        <Space>
          <span>总数: {summary.total}</span>
          <span>在线: <Tag color="green">{summary.online}</Tag></span>
          <span>报警: <Tag color="red">{summary.alarm}</Tag></span>
        </Space>
      }
    >
      <Table
        columns={columns}
        dataSource={forklifts}
        loading={loading}
        rowKey="id"
        pagination={{ pageSize: 10 }}
      />
    </Card>
  )
}
