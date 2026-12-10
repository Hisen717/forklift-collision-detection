import { useEffect, useState } from 'react'
import { Layout, Card, Row, Col, Statistic, List, Modal } from 'antd'
import { TrophyOutlined, WarningOutlined, SafetyOutlined } from '@ant-design/icons'
import apiClient from '../../services/api'
import { useAuthStore } from '../../services/authStore'
import wsService from '../../services/websocket'
import { useCollisionStore } from '../../stores/collisionStore'
import DrivingBehaviorChart from '../../components/DrivingBehaviorChart'
import SafetyScoreGauge from '../../components/SafetyScoreGauge'
import CollisionTimeline from '../../components/CollisionTimeline'
import VideoPlayer from '../../components/VideoPlayer'
import ReactECharts from 'echarts-for-react'

const { Header, Content } = Layout

export default function DriverDashboard() {
  const { user, logout } = useAuthStore()
  const [dashboardData, setDashboardData] = useState<any>(null)
  const [videoModalVisible, setVideoModalVisible] = useState(false)
  const [currentVideoUrl, setCurrentVideoUrl] = useState('')
  const { addCollision } = useCollisionStore()

  useEffect(() => {
    if (user?.id) {
      fetchDashboardData()

      // Connect WebSocket
      const token = localStorage.getItem('token')
      if (token) {
        wsService.connect(token)

        // Listen for collision events related to this driver
        wsService.on('collision_detected', (data) => {
          if (data.driver_id === user.id) {
            addCollision(data)
            fetchDashboardData() // Refresh dashboard data
          }
        })
      }

      return () => {
        wsService.disconnect()
      }
    }
  }, [user])

  const fetchDashboardData = async () => {
    try {
      const response = await apiClient.get(`/api/v1/dashboard/driver/${user?.id}`)
      setDashboardData(response.data)
    } catch (error) {
      console.error('获取仪表盘数据失败', error)
    }
  }

  const handlePlayVideo = (videoUrl: string) => {
    setCurrentVideoUrl(videoUrl)
    setVideoModalVisible(true)
  }

  // Prepare behavior trend chart data
  const behaviorTrendOption = {
    title: { text: '本周驾驶行为趋势' },
    tooltip: { trigger: 'axis' },
    legend: {
      data: ['安全评分', '违规次数'],
    },
    xAxis: {
      type: 'category',
      data: dashboardData?.weekly_trend?.map((d: any) => d.date) || [],
    },
    yAxis: [
      {
        type: 'value',
        name: '安全评分',
        min: 0,
        max: 100,
      },
      {
        type: 'value',
        name: '违规次数',
      },
    ],
    series: [
      {
        name: '安全评分',
        type: 'line',
        data: dashboardData?.weekly_trend?.map((d: any) => d.safety_score) || [],
        smooth: true,
        itemStyle: { color: '#52c41a' },
      },
      {
        name: '违规次数',
        type: 'bar',
        yAxisIndex: 1,
        data: dashboardData?.weekly_trend?.map((d: any) => d.violations) || [],
        itemStyle: { color: '#ff4d4f' },
      },
    ],
  }

  return (
    <Layout>
      <Header style={{ background: '#fff', padding: '0 24px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <h2>司机安全档案</h2>
        <div>
          <span style={{ marginRight: 16 }}>欢迎, {user?.full_name || user?.username}</span>
          <a onClick={logout}>退出</a>
        </div>
      </Header>
      <Content style={{ padding: 24 }}>
        {/* Statistics Cards */}
        <Row gutter={[16, 16]}>
          <Col span={6}>
            <Card>
              <Statistic
                title="安全评分"
                value={dashboardData?.safety_score || 100}
                suffix="/ 100"
                prefix={<SafetyOutlined />}
                valueStyle={{ color: '#3f8600' }}
              />
            </Card>
          </Col>
          <Col span={6}>
            <Card>
              <Statistic
                title="安全驾驶天数"
                value={dashboardData?.safe_driving_days || 0}
                suffix="天"
                prefix={<TrophyOutlined />}
                valueStyle={{ color: '#1890ff' }}
              />
            </Card>
          </Col>
          <Col span={6}>
            <Card>
              <Statistic
                title="本月碰撞"
                value={dashboardData?.this_month_collisions || 0}
                prefix={<WarningOutlined />}
                valueStyle={{ color: '#cf1322' }}
              />
            </Card>
          </Col>
          <Col span={6}>
            <Card>
              <Statistic
                title="安全排名"
                value={`${dashboardData?.safety_rank || 0} / ${dashboardData?.total_drivers || 0}`}
                prefix={<TrophyOutlined />}
              />
            </Card>
          </Col>
        </Row>

        {/* Safety Score Gauge and Behavior Trend */}
        <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
          <Col span={8}>
            <SafetyScoreGauge score={dashboardData?.safety_score || 100} />
          </Col>
          <Col span={16}>
            <Card>
              <ReactECharts option={behaviorTrendOption} style={{ height: 300 }} />
            </Card>
          </Col>
        </Row>

        {/* Driving Behavior Analysis */}
        <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
          <Col span={24}>
            <DrivingBehaviorChart
              data={dashboardData?.behavior_data || []}
              title="驾驶行为分析（最近7天）"
            />
          </Col>
        </Row>

        {/* Collision Timeline and Improvement Suggestions */}
        <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
          <Col span={16}>
            <CollisionTimeline
              events={dashboardData?.recent_collisions || []}
              onPlayVideo={handlePlayVideo}
            />
          </Col>
          <Col span={8}>
            <Card title="安全改进建议">
              <List
                dataSource={dashboardData?.improvement_suggestions || []}
                renderItem={(item: string) => (
                  <List.Item>
                    <List.Item.Meta description={item} />
                  </List.Item>
                )}
              />
            </Card>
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
