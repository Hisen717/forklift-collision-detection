import { useState, useEffect } from 'react'
import { Table, Button, Upload, message } from 'antd'
import { UploadOutlined } from '@ant-design/icons'
import apiClient from '../services/api'

export default function VideoList() {
  const [videos, setVideos] = useState([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    fetchVideos()
  }, [])

  const fetchVideos = async () => {
    try {
      const response = await apiClient.get('/api/v1/videos')
      setVideos(response.data)
    } catch (error) {
      console.error('获取视频列表失败', error)
    } finally {
      setLoading(false)
    }
  }

  const handleUpload = async (file: any) => {
    const formData = new FormData()
    formData.append('file', file)

    try {
      await apiClient.post('/api/v1/videos/upload', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      })
      message.success('视频上传成功')
      fetchVideos()
    } catch (error) {
      message.error('视频上传失败')
    }

    return false
  }

  const columns = [
    { title: 'ID', dataIndex: 'id', key: 'id' },
    { title: '文件名', dataIndex: 'filename', key: 'filename' },
    { title: '大小', dataIndex: 'file_size', key: 'file_size' },
    { title: '时长', dataIndex: 'duration', key: 'duration' },
    { title: '状态', dataIndex: 'status', key: 'status' },
    { title: '上传时间', dataIndex: 'uploaded_at', key: 'uploaded_at' },
    {
      title: '操作',
      key: 'action',
      render: () => <Button type="link">查看</Button>,
    },
  ]

  return (
    <div style={{ padding: 24 }}>
      <div style={{ marginBottom: 16, display: 'flex', justifyContent: 'space-between' }}>
        <h2>视频列表</h2>
        <Upload beforeUpload={handleUpload} showUploadList={false}>
          <Button icon={<UploadOutlined />}>上传视频</Button>
        </Upload>
      </div>
      <Table
        columns={columns}
        dataSource={videos}
        loading={loading}
        rowKey="id"
      />
    </div>
  )
}
