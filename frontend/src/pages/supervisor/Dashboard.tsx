import { useEffect, useState } from 'react'
import { Layout, Card, Row, Col, Statistic, Modal } from 'antd'
import { CarOutlined, WarningOutlined, CheckCircleOutlined } from '@ant-design/icons'
import ReactECharts from 'echarts-for-react'
import apiClient from '../../services/api'
import { useAuthStore } from '../../services/authStore'
import wsService from '../../services/websocket'
import { useCollisionStore } from '../../stores/collisionStore'
import RealtimeAlerts from '../../components/RealtimeAlerts'
import FleetManagement from '../../components/FleetManagement'
import CollisionTimeline from '../../components/CollisionTimeline'
import VideoPlayer from '../../components/VideoPlayer'

const { Header, Content } = Layout

export default function SupervisorDashboard() {
  const { user, logout } = useAuthStore()
  const [dashboardData, setDashboardData] = useState<any>(null)
  const [loading, setLoading] = useState(true)
  const [forklifts, setForklifts] = useState<any[]>([])
  const [videoModalVisible, setVideoModalVisible] = useState(false)
  const [currentVideoUrl, setCurrentVideoUrl] = useState('')
  const { addCollision, addRealtimeAlert } = useCollisionStore()

  useEffect(() => {
    fetchDashboardData()
    fetchForklifts()

    // Connect WebSocket
    const token = localStorage.getItem('token')
    if (token) {
      wsService.connect(token)

      // Listen for real-time collision events
      wsService.on('collision_detected', (data) => {
        addCollision(data)
        addRealtimeAlert(data)
        fetchDashboardData() // Refresh dashboard data
      })

      // Listen for forklift status updates
      wsService.on('forklift_status_update', (data) => {
        setForklifts(prev =>
          prev.map(f => f.id === data.forklift_id ? { ...f, ...data } : f)
        )
      })
    }

    return () => {
      wsService.disconnect()
    }
  }, [])

  const fetchDashboardData = async () => {
    try {
      const response = await apiClient.get('/api/v1/dashboard/supervisor')
      setDashboardData(response.data)
    } catch (error) {
      console.error('获取仪表盘数据失败', error)
    } finally {
      setLoading(false)
    }
  }

  const fetchForklifts = async () => {
    try {
      const response = await apiClient.get('/api/v1/forklifts')
      setForklifts(response.data)
    } catch (error) {
      console.error('获取叉车列表失败', error)
    }
  }

  const handlePlayVideo = (videoUrl: string) => {
    setCurrentVideoUrl(videoUrl)
    setVideoModalVisible(true)
  }

  const handleViewCollisionDetail = (collisionId: string) => {
    // Navigate to collision detail page or show modal
    console.log('View collision detail:', collisionId)
  }

  const handleViewForkliftDetail = (forkliftId: string) => {
    // Navigate to forklift detail page or show modal
    console.log('View forklift detail:', forkliftId)
  }

  const trendChartOption = {
    title: { text: '碰撞趋势（最近7天）' },
    tooltip: { trigger: 'axis' },
    xAxis: {
      type: 'category',
      data: dashboardData?.collision_trend?.map((d: any) => d.date) || [],
    },
    yAxis: { type: 'value' },
    series: [
      {
        data: dashboardData?.collision_trend?.map((d: any) => d.count) || [],
        type: 'line',
        smooth: true,
        areaStyle: {},
      },
    ],
  }

  const severityChartOption = {
    title: { text: '碰撞严重程度分布' },
    tooltip: { trigger: 'item' },
    series: [
      {
        type: 'pie',
        radius: '50%',
        data: Object.entries(dashboardData?.collision_by_severity || {}).map(([name, value]) => ({
          name,
          value,
        })),
      },
    ],
  }

  return (
    <Layout>
      <Header style={{ background: '#fff', padding: '0 24px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <h2>主管仪表盘</h2>
        <div>
          <span style={{ marginRight: 16 }}>欢迎, {user?.full_name || user?.username}</span>
          <a onClick={logout}>退出</a>
        </div>
      </Header>
      <Content style={{ padding: 24 }}>
        {/* Real-time Alerts */}
        <RealtimeAlerts onViewDetail={handleViewCollisionDetail} />

        {/* Statistics Cards */}
        <Row gutter={[16, 16]}>
          <Col span={6}>
            <Card>
              <Statistic
                title="在线叉车"
                value={dashboardData?.online_forklifts || 0}
                suffix={`/ ${dashboardData?.total_forklifts || 0}`}
                prefix={<CarOutlined />}
                valueStyle={{ color: '#3f8600' }}
              />
            </Card>
          </Col>
          <Col span={6}>
            <Card>
              <Statistic
                title="今日碰撞"
                value={dashboardData?.today_collisions || 0}
                prefix={<WarningOutlined />}
                valueStyle={{ color: '#cf1322' }}
              />
            </Card>
          </Col>
          <Col span={6}>
            <Card>
              <Statistic
                title="本周碰撞"
                value={dashboardData?.this_week_collisions || 0}
                prefix={<WarningOutlined />}
              />
            </Card>
          </Col>
          <Col span={6}>
            <Card>
              <Statistic
                title="系统状态"
                value="正常"
                prefix={<CheckCircleOutlined />}
                valueStyle={{ color: '#3f8600' }}
              />
            </Card>
          </Col>
        </Row>

        {/* Charts */}
        <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
          <Col span={12}>
            <Card>
              <ReactECharts option={trendChartOption} />
            </Card>
          </Col>
          <Col span={12}>
            <Card>
              <ReactECharts option={severityChartOption} />
            </Card>
          </Col>
        </Row>

        {/* Fleet Management */}
        <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
          <Col span={24}>
            <FleetManagement
              forklifts={forklifts}
              loading={loading}
              onViewDetail={handleViewForkliftDetail}
            />
          </Col>
        </Row>

        {/* Collision Timeline */}
        <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
          <Col span={24}>
            <CollisionTimeline
              events={dashboardData?.recent_collisions || []}
              onPlayVideo={handlePlayVideo}
            />
          </Col>
        </Row>

        {/* Video Modal */}
        <Modal
          title="碰撞视频回放"
          open={videoModalVisible}
          onCancel={() => setVideoModalVisible(false)}
          footer={null}
          width={800}
        >
          {currentVideoUrl && (
            <VideoPlayer src={currentVideoUrl} controls autoplay />
          )}
        </Modal>
      </Content>
    </Layout>
  )
}
