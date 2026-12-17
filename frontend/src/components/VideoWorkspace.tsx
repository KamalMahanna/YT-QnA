import { useState, useEffect, useRef } from 'react'
import { YouTubePlayer } from './YouTubePlayer'
import { ChatView } from './ChatView'
import { SummaryView } from './SummaryView'
import { TimelineStream } from './TimelineStream'
import type { ChatMessage, TimelineBeat, StudioTab } from '../types'
import { BACKEND_URL } from '../videos'
import { MessageSquare, FileText, Clock } from 'lucide-react'

const views = [
  { id: 'chat', label: 'Chat', icon: MessageSquare },
  { id: 'timeline', label: 'Transcript', icon: Clock },
  { id: 'summary', label: 'Summary', icon: FileText },
] as const

interface VideoWorkspaceProps {
  videoId: string
  active: boolean
  onTitle: (title: string) => void
  activeTab: StudioTab
  setActiveTab: (tab: StudioTab) => void
  geminiApiKey: string
  onAddVideos: (links?: string) => void
}

export function VideoWorkspace({
  videoId, active, onTitle, activeTab, setActiveTab, geminiApiKey, onAddVideos,
}: VideoWorkspaceProps) {
  const requests = useRef<AbortController | null>(null)
  useEffect(() => {
    const controller = new AbortController()
    requests.current = controller
    return () => controller.abort()
  }, [])

  // YouTube playhead sync & seeking
  const [currentTime, setCurrentTime] = useState<number>(0)
  const [seekTimestamp, setSeekTimestamp] = useState<number | null>(null)

  // Timeline beats state
  const [timeline, setTimeline] = useState<TimelineBeat[]>([])
  const [isLoadingTimeline, setIsLoadingTimeline] = useState(false)

  // Chat state & persistence
  const [messages, setMessages] = useState<ChatMessage[]>(() => {
    try {
      return JSON.parse(localStorage.getItem(`yt_chat_${videoId}`) || '[]')
    } catch {
      return []
    }
  })
  const [isStreaming, setIsStreaming] = useState(false)
  const [streamingTokens, setStreamingTokens] = useState('')
  const [streamingStatus, setStreamingStatus] = useState<string | null>(null)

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
    if (!active) {
      setCurrentTime(0)
      setSeekTimestamp(null)
    }
  }, [active])

  // Fetch chronological timeline when video is ready
  useEffect(() => {
    if (!active || timeline.length) return
    const controller = new AbortController()

    const fetchTimeline = async () => {
      setIsLoadingTimeline(true)
      try {
        const res = await fetch(`${BACKEND_URL}/api/video/timeline/${videoId}`, { signal: controller.signal })
        if (res.ok) {
          const data = await res.json()
          setTimeline(data.timeline || [])
        }
      } catch {
        // ignore
      } finally {
        if (!controller.signal.aborted) setIsLoadingTimeline(false)
      }
    }

    fetchTimeline()
    return () => controller.abort()
  }, [videoId, active, timeline.length])

  // Save messages to localStorage
  useEffect(() => {
    if (messages.length > 0 && !isStreaming) {
      localStorage.setItem(`yt_chat_${videoId}`, JSON.stringify(messages))
    }
  }, [messages, videoId, isStreaming])

  // Send conversational question & stream SSE
  const handleSendMessage = async (promptText: string) => {
    if (!videoId || !promptText.trim()) return

    const userMessage: ChatMessage = {
      id: `msg-${Date.now()}`,
      role: 'user',
      text: promptText,
      createdAt: Date.now(),
    }

    setMessages((prev) => [...prev, userMessage])
    setIsStreaming(true)
    setStreamingTokens('')
    setStreamingStatus(null)

    try {
      const historyContext = messages.map((m) => ({
        role: m.role,
        text: m.text,
      }))

      const response = await fetch(`${BACKEND_URL}/api/chat/stream`, {
        method: 'POST',
        signal: requests.current?.signal,
        headers: buildJsonHeaders(),
        body: JSON.stringify({
          video_id: videoId,
          prompt: promptText,
          history: historyContext,
        }),
      })

      if (!response.ok) {
        let detail = `Request failed (${response.status})`
        try {
          const errData = await response.json()
          detail = errData.detail || errData.error || detail
        } catch {
          // ignore non-JSON body
        }
        throw new Error(detail)
      }

      if (!response.body) {
        throw new Error('ReadableStream not supported by browser.')
      }

      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let pending = ''
      let accumulatedText = ''
      let streamError: string | null = null

      while (true) {
        const { value, done } = await reader.read()
        if (done) break

        pending += decoder.decode(value, { stream: true })
        const lines = pending.split('\n')
        pending = lines.pop() ?? ''

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            try {
              const eventData = JSON.parse(line.slice(6))
              if (eventData.type === 'status') {
                setStreamingStatus(eventData.message || 'Retrying request...')
              } else if (eventData.type === 'token') {
                setStreamingStatus(null)
                accumulatedText += eventData.token
                setStreamingTokens(accumulatedText)
              } else if (eventData.type === 'error') {
                streamError = eventData.error || 'Failed to generate response.'
              }
            } catch {
              // Ignore malformed events
            }
          }
        }
      }

      if (streamError) {
        throw new Error(streamError)
      }

      const assistantMessage: ChatMessage = {
        id: `asst-${Date.now()}`,
        role: 'model',
        text: accumulatedText || 'No response received from Gemini.',
        createdAt: Date.now(),
      }

      setMessages((prev) => [...prev, assistantMessage])
    } catch (err: any) {
      const errorMessage: ChatMessage = {
        id: `err-${Date.now()}`,
        role: 'model',
        text: `**Request Failed:** ${err.message}`,
        createdAt: Date.now(),
      }
      setMessages((prev) => [...prev, errorMessage])
    } finally {
      setIsStreaming(false)
      setStreamingTokens('')
      setStreamingStatus(null)
    }
  }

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

  const handleClearHistory = () => {
    if (videoId) {
      localStorage.removeItem(`yt_chat_${videoId}`)
      setMessages([])
    }
  }

  const handleSeek = (seconds: number) => {
    setSeekTimestamp(seconds)
  }

  if (!active) return null

  return (
    <>
      <div className="order-1 min-w-0 lg:col-start-1 lg:row-start-1">
        <YouTubePlayer
          videoId={videoId}
          seekTimestamp={seekTimestamp}
          onTimeUpdate={setCurrentTime}
          onPlayerReady={player => {
            const title = player.getVideoData?.().title
            if (title) onTitle(title)
          }}
        />
      </div>

      <div className="order-3 min-w-0 lg:col-start-2 lg:row-start-1 lg:row-span-2 bg-cream border-[3px] border-ink shadow-hard rounded-[20px] overflow-hidden flex flex-col h-[clamp(360px,calc(100svh-56.25vw-192px),600px)] lg:h-[clamp(555px,calc(100dvh-150px),800px)]">
        <div role="tablist" aria-label="Studio views" className="grid grid-cols-3 border-b-[3px] border-ink gap-1 p-1.5 sm:p-2.5">
          {views.map(({ id, label, icon: Icon }, index) => (
            <button
              key={id}
              id={`tab-${id}`}
              role="tab"
              aria-selected={activeTab === id}
              aria-controls="studio-panel"
              tabIndex={activeTab === id ? 0 : -1}
              onClick={() => setActiveTab(id)}
              onKeyDown={event => {
                if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return
                event.preventDefault()
                const next = event.key === 'Home' ? 0 : event.key === 'End' ? views.length - 1
                  : (index + (event.key === 'ArrowRight' ? 1 : -1) + views.length) % views.length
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
        <div id="studio-panel" role="tabpanel" aria-labelledby={`tab-${activeTab}`} className="flex-1 min-h-0">
          {activeTab === 'timeline' && (
            <TimelineStream
              timeline={timeline}
              currentTime={currentTime}
              onSeek={handleSeek}
              isLoading={isLoadingTimeline}
            />
          )}

          {activeTab === 'chat' && (
            <ChatView
              messages={messages}
              onSendMessage={handleSendMessage}
              isStreaming={isStreaming}
              streamingTokens={streamingTokens}
              streamingStatus={streamingStatus}
              onSeek={handleSeek}
              onClearHistory={handleClearHistory}
              onAddVideos={onAddVideos}
            />
          )}

          {activeTab === 'summary' && (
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
