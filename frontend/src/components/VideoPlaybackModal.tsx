import { Modal, Tabs } from 'antd'
import { useState } from 'react'
import VideoPlayer from './VideoPlayer'
import MultiVideoPlayer from './MultiVideoPlayer'

interface VideoSource {
  id: string
  name: string
  url: string
  poster?: string
}

interface VideoPlaybackModalProps {
  visible: boolean
  onClose: () => void
  collision: {
    id: string
    timestamp: string
    videos: VideoSource[]
  } | null
}

export default function VideoPlaybackModal({ visible, onClose, collision }: VideoPlaybackModalProps) {
  const [activeTab, setActiveTab] = useState('single')

  if (!collision) return null

  const items = [
    {
      key: 'single',
      label: '单路播放',
      children: collision.videos.length > 0 ? (
        <VideoPlayer
          src={collision.videos[0].url}
          poster={collision.videos[0].poster}
          controls
          autoplay
          height={500}
        />
      ) : (
        <div>暂无视频</div>
      ),
    },
    {
      key: 'multi',
      label: '多路同步播放',
      children: collision.videos.length > 0 ? (
        <MultiVideoPlayer videos={collision.videos} columns={2} />
      ) : (
        <div>暂无视频</div>
      ),
    },
  ]

  return (
    <Modal
      title={`碰撞视频回放 - ${collision.timestamp}`}
      open={visible}
      onCancel={onClose}
      footer={null}
      width={1000}
      destroyOnClose
    >
      <Tabs activeKey={activeTab} onChange={setActiveTab} items={items} />
    </Modal>
  )
}
