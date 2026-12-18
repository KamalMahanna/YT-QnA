import React, { useEffect, useRef } from 'react'

interface YouTubePlayerProps {
  videoId: string
  onPlayerReady?: (player: any) => void
  seek?: { seconds: number } | null
}

declare global {
  interface Window {
    YT: any
    onYouTubeIframeAPIReady: () => void
  }
}

export const YouTubePlayer: React.FC<YouTubePlayerProps> = ({
  videoId,
  onPlayerReady,
  seek,
}) => {
  const containerRef = useRef<HTMLDivElement>(null)
  const pending = useRef(seek)
  const playerRef = useRef<any>(null)
  useEffect(() => {
    if (!window.YT && !document.querySelector('script[src="https://www.youtube.com/iframe_api"]')) {
      const tag = document.createElement('script')
      tag.src = 'https://www.youtube.com/iframe_api'
      const firstScriptTag = document.getElementsByTagName('script')[0]
      firstScriptTag.parentNode?.insertBefore(tag, firstScriptTag)
    }

    const initPlayer = () => {
      if (!window.YT || !window.YT.Player || !containerRef.current) return

      if (playerRef.current) {
        try {
          playerRef.current.destroy()
          playerRef.current = null
        } catch {
          // ignore
        }
      }

      // YouTube replaces its target element. Keep React's container stable across remounts.
      const target = document.createElement('div')
      containerRef.current.replaceChildren(target)
      playerRef.current = new window.YT.Player(target, {
        width: '100%',
        height: '100%',
        videoId: videoId,
        playerVars: {
          autoplay: 0,
          modestbranding: 1,
          rel: 0,
        },
        events: {
          onReady: (event: any) => {
            if (pending.current) {
              event.target.seekTo(pending.current.seconds, true)
              event.target.playVideo()
              pending.current = null
            }
            if (onPlayerReady) onPlayerReady(event.target)
          },
        },
      })
    }

    if (window.YT && window.YT.Player) {
      initPlayer()
    } else {
      window.onYouTubeIframeAPIReady = initPlayer
    }

    return () => {
      if (window.onYouTubeIframeAPIReady === initPlayer) window.onYouTubeIframeAPIReady = () => {}
      if (playerRef.current && playerRef.current.destroy) {
        try {
          playerRef.current.destroy()
          playerRef.current = null
        } catch {
          // ignore
        }
      }
    }
  }, [videoId])

  useEffect(() => {
    pending.current = seek
    if (seek && playerRef.current?.seekTo) {
      playerRef.current.seekTo(seek.seconds, true)
      playerRef.current.playVideo()
      pending.current = null
    }
  }, [seek])

  return (
    <div className="w-full p-[6px] bg-cream rounded-[20px] border-[3px] border-ink shadow-[4px_4px_0_#2B1608]">
      <div className="relative w-full aspect-video rounded-[12px] overflow-hidden border-[3px] border-ink bg-black">
        <div ref={containerRef} className="w-full h-full" />
      </div>
    </div>
  )
}
