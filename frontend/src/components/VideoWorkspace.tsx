import { useState, useEffect, useRef } from 'react'
import { YouTubePlayer } from './YouTubePlayer'
import { ChatView } from './ChatView'
import { SummaryView } from './SummaryView'
import type { useChatHistory } from '../useChatHistory'
import type { StudioTab } from '../types'
import { BACKEND_URL } from '../videos'
import { MessageSquare, FileText } from 'lucide-react'

const views = [
  { id: 'chat', label: 'Chat', icon: MessageSquare },
  { id: 'summary', label: 'Summary', icon: FileText },
] as const

interface VideoWorkspaceProps {
  chats: ReturnType<typeof useChatHistory>
  videoId: string
  active: boolean
  readOnly: boolean
  onTitle: (title: string) => void
  activeTab: StudioTab
  setActiveTab: (tab: StudioTab) => void
  geminiApiKey: string
  onAddVideos: (links?: string) => void
}

export function VideoWorkspace({
  chats, videoId, active, readOnly, onTitle, activeTab, setActiveTab, geminiApiKey, onAddVideos,
}: VideoWorkspaceProps) {
  const requests = useRef<AbortController | null>(null)
  useEffect(() => {
    const controller = new AbortController()
    requests.current = controller
    return () => controller.abort()
  }, [])

  const [seekTimestamp, setSeekTimestamp] = useState<number | null>(null)
  const session = chats.activeFor(videoId)

  // Summary & TTS Audio state
  const [summary, setSummary] = useState(() => localStorage.getItem(`yt_summary_${videoId}`))
  const [isLoadingSummary, setIsLoadingSummary] = useState(false)
  const [summaryError, setSummaryError] = useState<string | null>(null)
  const [audioBlob, setAudioBlob] = useState<Blob | null>(null)
  const [isLoadingAudio, setIsLoadingAudio] = useState(false)
  const [audioError, setAudioError] = useState<string | null>(null)

  const buildJsonHeaders = () => {
    const headers: Record<string, string> = { 'Content-Type': 'application/json' }
    if (geminiApiKey.trim()) {
      headers['X-Gemini-Api-Key'] = geminiApiKey.trim()
    }
    return headers
  }

  useEffect(() => {
    if (!active) setSeekTimestamp(null)
  }, [active])

  // Generate Summary
  const handleGenerateSummary = async (force = false) => {
    if (!videoId) return
    setIsLoadingSummary(true)
    setSummaryError(null)
    if (force) {
      setAudioBlob(null)
      setAudioError(null)
    }

    try {
      const res = await fetch(`${BACKEND_URL}/api/video/summary`, {
        method: 'POST',
        signal: requests.current?.signal,
        headers: buildJsonHeaders(),
        body: JSON.stringify({ video_id: videoId, force }),
      })
      const data = await res.json()
      if (!res.ok) {
        setSummaryError(data.detail || data.error || 'Failed to generate summary.')
      } else if (data.summary) {
        setSummary(data.summary)
        localStorage.setItem(`yt_summary_${videoId}`, data.summary)
      }
    } catch (err: any) {
      setSummaryError(err?.message || 'Network error generating summary.')
    } finally {
      setIsLoadingSummary(false)
    }
  }

  // Fetch TTS Audio
  const handleFetchAudio = async () => {
    if (!summary) return
    setIsLoadingAudio(true)
    setAudioError(null)

    try {
      const res = await fetch(`${BACKEND_URL}/api/video/tts`, {
        method: 'POST',
        signal: requests.current?.signal,
        headers: buildJsonHeaders(),
        body: JSON.stringify({ text: summary, video_id: videoId }),
      })
      if (res.ok) {
        const blob = await res.blob()
        setAudioBlob(blob)
      } else {
        let detail = `Audio generation failed (${res.status})`
        try {
          const errData = await res.json()
          detail = errData.detail || errData.error || detail
        } catch {
          // ignore
        }
        setAudioError(detail)
      }
    } catch (err: any) {
      setAudioError(err?.message || 'Network error generating audio.')
    } finally {
      setIsLoadingAudio(false)
    }
  }

  const handleSeek = (seconds: number) => {
    setSeekTimestamp(seconds)
  }

  if (!active) return null
  const visibleTab = readOnly ? 'chat' : activeTab
  const availableViews = readOnly ? views.slice(0, 1) : views

  return (
    <>
      <div className="order-1 min-w-0 lg:col-start-1 lg:row-start-1">
        <YouTubePlayer
          videoId={videoId}
          seekTimestamp={seekTimestamp}
          onPlayerReady={player => {
            const title = player.getVideoData?.().title
            if (title) onTitle(title)
          }}
        />
      </div>

      <div className="order-3 min-w-0 lg:col-start-2 lg:row-start-1 lg:row-span-2 bg-cream border-[3px] border-ink shadow-hard rounded-[20px] overflow-hidden flex flex-col h-[clamp(360px,calc(100svh-56.25vw-192px),600px)] lg:h-[clamp(555px,calc(100dvh-150px),800px)]">
        <div role="tablist" aria-label="Studio views" className="grid grid-flow-col auto-cols-fr border-b-[3px] border-ink gap-1 p-1.5 sm:p-2.5">
          {availableViews.map(({ id, label, icon: Icon }, index) => (
            <button
              key={id}
              id={`tab-${id}`}
              role="tab"
              aria-selected={visibleTab === id}
              aria-controls="studio-panel"
              tabIndex={visibleTab === id ? 0 : -1}
              onClick={() => setActiveTab(id)}
              onKeyDown={event => {
                if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return
                event.preventDefault()
                const next = event.key === 'Home' ? 0 : event.key === 'End' ? availableViews.length - 1
                  : (index + (event.key === 'ArrowRight' ? 1 : -1) + availableViews.length) % availableViews.length
                setActiveTab(views[next].id)
                document.getElementById(`tab-${views[next].id}`)?.focus()
              }}
              className="inline-flex justify-center items-center gap-2 rounded-xl min-h-11 font-extrabold text-sm sm:text-base cursor-pointer hover:bg-sesame aria-selected:bg-ink aria-selected:text-cream"
            >
              <Icon size={17} className="hidden sm:block" aria-hidden="true" />
              {label}
            </button>
          ))}
        </div>
        <div id="studio-panel" role="tabpanel" aria-labelledby={`tab-${visibleTab}`} className="flex-1 min-h-0">
          {visibleTab === 'chat' && (
            <ChatView
              key={session?.id ?? 'new'}
              session={session}
              readOnly={readOnly}
              onSendMessage={text => chats.send(videoId, text, buildJsonHeaders())}
              onSeek={handleSeek}
              onNewChat={() => chats.select(videoId, null)}
              onAddVideos={onAddVideos}
            />
          )}

          {visibleTab === 'summary' && (
            <SummaryView
              summary={summary}
              isLoadingSummary={isLoadingSummary}
              summaryError={summaryError}
              onGenerateSummary={handleGenerateSummary}
              audioBlob={audioBlob}
              isLoadingAudio={isLoadingAudio}
              audioError={audioError}
              onFetchAudio={handleFetchAudio}
              onSeek={handleSeek}
            />
          )}
        </div>
      </div>
    </>
  )
}
