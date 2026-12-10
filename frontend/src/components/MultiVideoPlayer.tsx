import { Row, Col, Card } from 'antd'
import VideoPlayer from './VideoPlayer'

interface VideoSource {
  id: string
  name: string
  url: string
  poster?: string
}

interface MultiVideoPlayerProps {
  videos: VideoSource[]
  columns?: number
}

export default function MultiVideoPlayer({ videos, columns = 2 }: MultiVideoPlayerProps) {
  const span = 24 / columns

  return (
    <Row gutter={[16, 16]}>
      {videos.map((video) => (
        <Col key={video.id} span={span}>
          <Card title={video.name} size="small">
            <VideoPlayer
              src={video.url}
              poster={video.poster}
              controls
              height={300}
            />
          </Card>
        </Col>
      ))}
    </Row>
  )
}
