import { useState, useEffect } from 'react'
import { Table, Tag, Button, Space } from 'antd'
import apiClient from '../services/api'

export default function CollisionList() {
  const [collisions, setCollisions] = useState([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    fetchCollisions()
  }, [])

  const fetchCollisions = async () => {
    try {
      const response = await apiClient.get('/api/v1/collisions')
      setCollisions(response.data)
    } catch (error) {
      console.error('获取碰撞列表失败', error)
    } finally {
      setLoading(false)
    }
  }

  const columns = [
    { title: 'ID', dataIndex: 'id', key: 'id' },
    {
      title: '严重程度',
      dataIndex: 'severity',
      key: 'severity',
      render: (severity: string) => {
        const colorMap: any = {
          low: 'green',
          medium: 'orange',
          high: 'red',
          critical: 'purple',
        }
        return <Tag color={colorMap[severity]}>{severity}</Tag>
      },
    },
    { title: '原因', dataIndex: 'reason', key: 'reason' },
    {
      title: '状态',
      dataIndex: 'status',
      key: 'status',
      render: (status: string) => <Tag>{status}</Tag>,
    },
    { title: '时间', dataIndex: 'collision_time', key: 'collision_time' },
    { title: '位置', dataIndex: 'location', key: 'location' },
    {
      title: '操作',
      key: 'action',
      render: () => (
        <Space>
          <Button type="link">查看详情</Button>
          <Button type="link">查看视频</Button>
        </Space>
      ),
    },
  ]

  return (
    <div style={{ padding: 24 }}>
      <h2>碰撞事件列表</h2>
      <Table
        columns={columns}
        dataSource={collisions}
        loading={loading}
        rowKey="id"
      />
    </div>
  )
}
