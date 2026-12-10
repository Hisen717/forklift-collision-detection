import { useEffect, useRef } from 'react'
import videojs from 'video.js'
import 'video.js/dist/video-js.css'
import type Player from 'video.js/dist/types/player'

interface VideoPlayerProps {
  src: string
  poster?: string
  autoplay?: boolean
  controls?: boolean
  width?: number | string
  height?: number | string
  onReady?: (player: Player) => void
}

export default function VideoPlayer({
  src,
  poster,
  autoplay = false,
  controls = true,
  width = '100%',
  height = 360,
  onReady,
}: VideoPlayerProps) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const playerRef = useRef<Player | null>(null)

  useEffect(() => {
    if (!videoRef.current) return

    const player = videojs(videoRef.current, {
      autoplay,
      controls,
      responsive: true,
      fluid: true,
      sources: [{ src, type: 'video/mp4' }],
      poster,
    })

    playerRef.current = player

    player.ready(() => {
      onReady?.(player)
    })

    return () => {
      if (playerRef.current) {
        playerRef.current.dispose()
        playerRef.current = null
      }
    }
  }, [src])

  return (
    <div data-vjs-player style={{ width, height }}>
      <video ref={videoRef} className="video-js vjs-big-play-centered" />
    </div>
  )
}
