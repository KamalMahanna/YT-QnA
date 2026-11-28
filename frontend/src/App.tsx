import React, { useState, useEffect } from 'react'
import { MotionConfig } from 'motion/react'
import { Navbar } from './components/Navbar'
import { Sidebar } from './components/Sidebar'
import { HeroSection } from './components/HeroSection'
import { StorylineSection } from './components/StorylineSection'
import { YouTubePlayer } from './components/YouTubePlayer'
import { ChatView } from './components/ChatView'
import { SummaryView } from './components/SummaryView'
import { TimelineStream } from './components/TimelineStream'
import { Section, StickerButton, StickerCard, StickerLabel } from './components/StickerPrimitives'
import type { ChatMessage, VideoStatus, TimelineBeat } from './types'
import { MessageSquare, FileText, AlertCircle, Clock, KeyRound } from 'lucide-react'

const BACKEND_URL = import.meta.env.VITE_BACKEND_URL || ''

const formatSeconds = (sec: number) => {
  const m = Math.floor(sec / 60)
  const s = Math.floor(sec % 60)
  return `${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`
}

export const App: React.FC = () => {
  const [url, setUrl] = useState('')
  const [videoId, setVideoId] = useState<string | null>(null)
  const [forceReindex, setForceReindex] = useState(false)
  const [activeTab, setActiveTab] = useState<'timeline' | 'chat' | 'summary'>('timeline')

  // Sidebar state & persistence
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState<boolean>(() => {
    return localStorage.getItem('yt_sidebar_collapsed') === 'true'
  })
  const [recentVideos, setRecentVideos] = useState<string[]>(() => {
    try {
      return JSON.parse(localStorage.getItem('yt_recent_videos') || '[]')
    } catch {
      return []
    }
  })

  // Backend connection & health
  const [backendStatus, setBackendStatus] = useState<'connected' | 'waking' | 'error'>('waking')
  const [videoStatus, setVideoStatus] = useState<VideoStatus | null>(null)
  const [isProcessing, setIsProcessing] = useState(false)

  // YouTube playhead sync & seeking
  const [currentTime, setCurrentTime] = useState<number>(0)
  const [isPlaying, setIsPlaying] = useState<boolean>(false)
  const [seekTimestamp, setSeekTimestamp] = useState<number | null>(null)

  // Timeline beats state
  const [timeline, setTimeline] = useState<TimelineBeat[]>([])
  const [isLoadingTimeline, setIsLoadingTimeline] = useState(false)

  // Chat state & persistence
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [isStreaming, setIsStreaming] = useState(false)
  const [streamingTokens, setStreamingTokens] = useState('')
  const [streamingStatus, setStreamingStatus] = useState<string | null>(null)

  // Summary & TTS Audio state
  const [summary, setSummary] = useState<string | null>(null)
  const [isLoadingSummary, setIsLoadingSummary] = useState(false)
  const [summaryError, setSummaryError] = useState<string | null>(null)
  const [audioBlob, setAudioBlob] = useState<Blob | null>(null)
  const [isLoadingAudio, setIsLoadingAudio] = useState(false)
  const [audioError, setAudioError] = useState<string | null>(null)

  // Optional user-provided Gemini API key (session-only BYOK)
  const [geminiApiKey, setGeminiApiKey] = useState<string>(() => {
    try {
      return sessionStorage.getItem('yt_gemini_api_key') || ''
    } catch {
      return ''
    }
  })
  const [keyDraft, setKeyDraft] = useState<string>(geminiApiKey)
  const [showKeyPanel, setShowKeyPanel] = useState(false)
  const [revealKey, setRevealKey] = useState(false)

  const buildJsonHeaders = () => {
    const headers: Record<string, string> = { 'Content-Type': 'application/json' }
    if (geminiApiKey.trim()) {
      headers['X-Gemini-Api-Key'] = geminiApiKey.trim()
    }
    return headers
  }

  // Health check on mount (wake up Render backend)
  useEffect(() => {
    let isMounted = true

    const checkHealth = async () => {
      try {
        const res = await fetch(`${BACKEND_URL}/api/health`)
        if (res.ok && isMounted) {
          setBackendStatus('connected')
        } else if (isMounted) {
          setBackendStatus('waking')
        }
      } catch {
        if (isMounted) setBackendStatus('waking')
      }
    }

    checkHealth()
    const interval = setInterval(checkHealth, 15000)
    return () => {
      isMounted = false
      clearInterval(interval)
    }
  }, [])

  // Load chat & summary cache from localStorage when videoId changes
  useEffect(() => {
    if (!videoId) return

    setTimeline([])
    setCurrentTime(0)
    setIsPlaying(false)

    const storedChat = localStorage.getItem(`yt_chat_${videoId}`)
    if (storedChat) {
      try {
        setMessages(JSON.parse(storedChat))
      } catch {
        setMessages([])
      }
    } else {
      setMessages([])
    }

    const storedSummary = localStorage.getItem(`yt_summary_${videoId}`)
    if (storedSummary) {
      setSummary(storedSummary)
    } else {
      setSummary(null)
    }
    setSummaryError(null)
    setAudioBlob(null)
    setAudioError(null)
  }, [videoId])

  // Fetch chronological timeline when video is ready
  useEffect(() => {
    if (!videoId || videoStatus?.status !== 'ready') return

    const fetchTimeline = async () => {
      setIsLoadingTimeline(true)
      try {
        const res = await fetch(`${BACKEND_URL}/api/video/timeline/${videoId}`)
        if (res.ok) {
          const data = await res.json()
          setTimeline(data.timeline || [])
        }
      } catch {
        // ignore
      } finally {
        setIsLoadingTimeline(false)
      }
    }

    fetchTimeline()
  }, [videoId, videoStatus?.status])

  // Save messages to localStorage
  useEffect(() => {
    if (videoId && messages.length > 0) {
      localStorage.setItem(`yt_chat_${videoId}`, JSON.stringify(messages))
    }
  }, [messages, videoId])

  const saveRecentVideo = (vid: string) => {
    setRecentVideos((prev) => {
      const next = [vid, ...prev.filter((id) => id !== vid)].slice(0, 8)
      localStorage.setItem('yt_recent_videos', JSON.stringify(next))
      return next
    })
  }

  // Process video
  const handleProcess = async (force: boolean) => {
    if (!url.trim()) return

    setIsProcessing(true)
    setVideoStatus({ status: 'processing', stage: 'contacting_server' })

    try {
      const res = await fetch(`${BACKEND_URL}/api/video/process`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url: url.trim(), force }),
      })

      const data = await res.json()

      if (res.status === 200) {
        setVideoId(data.video_id)
        saveRecentVideo(data.video_id)
        setVideoStatus({ status: 'ready', chunk_count: data.chunk_count })
        setIsProcessing(false)
      } else if (res.status === 202) {
        setVideoId(data.video_id)
        setVideoStatus({ status: 'processing', stage: 'indexing' })
        pollVideoStatus(data.video_id)
      } else {
        setVideoStatus({ status: 'failed', error: data.detail || data.error || 'Failed to process' })
        setIsProcessing(false)
      }
    } catch (err: any) {
      setVideoStatus({ status: 'failed', error: err.message || 'Network error' })
      setIsProcessing(false)
    }
  }

  // Poll video status while indexing
  const pollVideoStatus = async (vid: string) => {
    const pollInterval = setInterval(async () => {
      try {
        const res = await fetch(`${BACKEND_URL}/api/video/status/${vid}`)
        const data = await res.json()

        if (data.status === 'ready') {
          clearInterval(pollInterval)
          saveRecentVideo(vid)
          setVideoStatus({ status: 'ready', chunk_count: data.chunk_count })
          setIsProcessing(false)
        } else if (data.status === 'failed') {
          clearInterval(pollInterval)
          setVideoStatus({ status: 'failed', error: data.error })
          setIsProcessing(false)
        }
      } catch {
        // Continue polling
      }
    }, 2000)
  }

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
      let accumulatedText = ''
      let streamError: string | null = null

      while (true) {
        const { value, done } = await reader.read()
        if (done) break

        const chunkStr = decoder.decode(value, { stream: true })
        const lines = chunkStr.split('\n')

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
              // Ignore partial JSON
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

  const handleAnalyzeFocus = () => {
    const inputEl = document.getElementById('hero-url-input') as HTMLInputElement | null
    if (inputEl) {
      inputEl.scrollIntoView({ behavior: 'smooth', block: 'center' })
      setTimeout(() => inputEl.focus(), 250)
    } else {
      window.scrollTo({ top: 0, behavior: 'smooth' })
    }
  }

  return (
    <MotionConfig reducedMotion="user">
      <div className="min-h-screen flex font-sans bg-paper text-ink selection:bg-sesame selection:text-ink">
        {/* Minimizable Cream Sidebar */}
        <Sidebar
          isCollapsed={isSidebarCollapsed}
          setIsCollapsed={(val) => {
            setIsSidebarCollapsed(val)
            localStorage.setItem('yt_sidebar_collapsed', String(val))
          }}
          activeTab={activeTab}
          setActiveTab={setActiveTab}
          videoId={videoId}
          recentVideos={recentVideos}
          onSelectVideo={(vid) => {
            setVideoId(vid)
            setUrl(`https://www.youtube.com/watch?v=${vid}`)
            setVideoStatus({ status: 'ready' })
          }}
        />

        {/* Main Content Area pushed over by sidebar on desktop */}
        <div
          className={`flex-1 flex flex-col min-w-0 transition-[padding-left] duration-200 ease-out motion-reduce:transition-none ${
            isSidebarCollapsed ? 'md:pl-16' : 'md:pl-64'
          }`}
        >
          {/* 1. Orange 80px Navbar */}
          <Navbar
            backendStatus={backendStatus}
            onToggleSidebar={() => {
              setIsSidebarCollapsed((prev) => {
                const next = !prev
                localStorage.setItem('yt_sidebar_collapsed', String(next))
                return next
              })
            }}
            onAnalyzeAction={handleAnalyzeFocus}
          />

          <main className="flex-1">
            {/* 2. Editorial Sticker Hero Section */}
            <HeroSection
              url={url}
              setUrl={setUrl}
              onProcess={handleProcess}
              isProcessing={isProcessing}
              forceReindex={forceReindex}
              setForceReindex={setForceReindex}
            />

            {/* 3. Alternating Cream / Orange / Brown Storyline & Architecture Bands */}
            <StorylineSection />

            {/* 4. Interactive Studio Workspace (Orange Band with Cream Sticker Panels) */}
            <Section id="studio-workspace" band="paper">
              <div className="flex flex-col gap-8">
                {/* Workspace Title, Optional Gemini Key & Active Video Sticker */}
                <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b-[3px] border-ink pb-6">
                  <div className="space-y-3">
                    <StickerLabel>Interactive Workspace</StickerLabel>
                    <h2 className="font-display text-ink text-[clamp(40px,5.4vw,84px)] leading-[0.98] tracking-tight">
                      Studio Environment
                    </h2>
                  </div>

                  <div className="flex flex-wrap items-center gap-3">
                    <StickerButton
                      size="sm"
                      variant={geminiApiKey ? 'sesame' : 'primary'}
                      onClick={() => {
                        setKeyDraft(geminiApiKey)
                        setShowKeyPanel((prev) => !prev)
                      }}
                    >
                      <KeyRound className="w-4 h-4" aria-hidden="true" />
                      <span>{geminiApiKey ? 'Gemini Key: Personal' : 'Add Gemini Key'}</span>
                    </StickerButton>

                    {videoId && (
                      <StickerLabel tone="sesame" tabularNums>
                        Video: {videoId}
                      </StickerLabel>
                    )}
                  </div>
                </div>

                {/* Optional BYOK Gemini Key Panel */}
                {showKeyPanel && (
                  <StickerCard className="p-5 sm:p-6 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2.5">
                        <StickerLabel shadow={false}>Optional BYOK</StickerLabel>
                        <h3 className="text-[18px] font-extrabold text-ink">
                          Personal Gemini API Key
                        </h3>
                      </div>
                      <button
                        type="button"
                        onClick={() => setRevealKey((prev) => !prev)}
                        className="text-[14px] font-extrabold text-ink underline decoration-[2px] underline-offset-4 cursor-pointer"
                      >
                        {revealKey ? 'Hide Key' : 'Show Key'}
                      </button>
                    </div>

                    <p className="text-[16px] leading-[1.6] text-muted">
                      Optional: paste your own Gemini API key to run Q&amp;A, summaries, and voice briefings against your personal quota. Kept only in this browser session and never stored on our server.
                    </p>

                    <div className="flex flex-col sm:flex-row items-stretch gap-3">
                      <label htmlFor="byok-gemini-input" className="sr-only">
                        Personal Gemini API key
                      </label>
                      <input
                        id="byok-gemini-input"
                        type={revealKey ? 'text' : 'password'}
                        value={keyDraft}
                        onChange={(e) => setKeyDraft(e.target.value)}
                        placeholder="AIza..."
                        className="flex-1 min-w-0 px-4 py-3 rounded-[14px] border-[3px] border-ink bg-cream text-[16px] text-ink placeholder:text-muted"
                      />
                      <StickerButton
                        size="sm"
                        variant="secondary"
                        onClick={() => {
                          const cleaned = keyDraft.trim()
                          setGeminiApiKey(cleaned)
                          try {
                            if (cleaned) {
                              sessionStorage.setItem('yt_gemini_api_key', cleaned)
                            } else {
                              sessionStorage.removeItem('yt_gemini_api_key')
                            }
                          } catch {
                            // ignore storage errors
                          }
                          setShowKeyPanel(false)
                        }}
                      >
                        Save Key
                      </StickerButton>
                      {geminiApiKey && (
                        <StickerButton
                          size="sm"
                          variant="primary"
                          onClick={() => {
                            setGeminiApiKey('')
                            setKeyDraft('')
                            try {
                              sessionStorage.removeItem('yt_gemini_api_key')
                            } catch {
                              // ignore
                            }
                            setShowKeyPanel(false)
                          }}
                        >
                          Use Server Key
                        </StickerButton>
                      )}
                    </div>
                  </StickerCard>
                )}

                {/* Error notification if video processing failed */}
                {videoStatus?.status === 'failed' && (
                  <StickerCard className="p-4 sm:p-5 flex items-center gap-3.5 bg-sesame">
                    <AlertCircle className="w-5 h-5 text-ink shrink-0" aria-hidden="true" />
                    <span className="text-[16px] font-extrabold text-ink leading-snug">
                      {videoStatus.error || 'Failed to process video.'}
                    </span>
                  </StickerCard>
                )}

                {/* Video Processing State Banner */}
                {isProcessing && (
                  <StickerCard className="p-5 flex items-center justify-between gap-4">
                    <div className="flex items-center gap-4">
                      <span
                        className="w-4 h-4 rounded-[4px] bg-ink animate-stepped-blink shrink-0"
                        aria-hidden="true"
                      />
                      <div>
                        <p className="text-[18px] font-extrabold text-ink">
                          Extracting &amp; indexing transcript...
                        </p>
                        <p className="text-[16px] text-muted">
                          Partitioning Pinecone vectors &amp; caching chunks
                        </p>
                      </div>
                    </div>
                  </StickerCard>
                )}

                {/* Studio Empty State when no video is loaded yet */}
                {!videoId && !isProcessing && (
                  <StickerCard className="p-8 sm:p-14 flex flex-col items-center justify-center text-center gap-5">
                    <StickerLabel>Awaiting Stream</StickerLabel>
                    <h3 className="font-display text-[32px] sm:text-[42px] leading-tight text-ink">
                      Studio Awaiting Video Stream
                    </h3>
                    <p className="text-[18px] leading-[1.6] text-muted max-w-lg">
                      Paste any YouTube lecture link in the top input or select one of the curated lectures above to load the synchronized playhead, transcript beats, and conversational intelligence.
                    </p>
                    <StickerButton variant="primary" onClick={handleAnalyzeFocus}>
                      Paste a YouTube Link
                    </StickerButton>
                  </StickerCard>
                )}

                {/* Loaded Video View: 5/7 Split Layout with Sticky Player */}
                {videoId && (
                  <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
                    {/* Left Column: Sticky Framed YouTube Player */}
                    <div className="lg:col-span-5 lg:sticky lg:top-24 flex flex-col gap-4">
                      <YouTubePlayer
                        videoId={videoId}
                        seekTimestamp={seekTimestamp}
                        onTimeUpdate={(time, playing) => {
                          setCurrentTime(time)
                          setIsPlaying(playing)
                        }}
                      />

                      <StickerCard className="p-4 flex flex-wrap items-center justify-between gap-2 text-[14px] font-extrabold text-ink">
                        <div className="flex items-center gap-2">
                          <StickerLabel tone={isPlaying ? 'sesame' : 'cream'} shadow={false} tabularNums>
                            {isPlaying ? 'Playing' : 'Paused'} • {formatSeconds(currentTime)}
                          </StickerLabel>
                        </div>
                        <span className="tabular-nums">ID: {videoId}</span>
                        {videoStatus?.chunk_count !== undefined && (
                          <span className="tabular-nums">{videoStatus.chunk_count} beats</span>
                        )}
                      </StickerCard>
                    </div>

                    {/* Right Column: Sticker Tabs & Content Panels */}
                    <div className="lg:col-span-7 flex flex-col gap-5">
                      <div role="tablist" aria-label="Studio views" className="flex flex-wrap gap-3">
                        <StickerButton
                          role="tab"
                          aria-selected={activeTab === 'timeline'}
                          size="sm"
                          variant={activeTab === 'timeline' ? 'secondary' : 'primary'}
                          onClick={() => setActiveTab('timeline')}
                        >
                          <Clock className="w-4 h-4" aria-hidden="true" />
                          <span>Storyline Beats</span>
                        </StickerButton>
                        <StickerButton
                          role="tab"
                          aria-selected={activeTab === 'chat'}
                          size="sm"
                          variant={activeTab === 'chat' ? 'secondary' : 'primary'}
                          onClick={() => setActiveTab('chat')}
                        >
                          <MessageSquare className="w-4 h-4" aria-hidden="true" />
                          <span>Interactive Q&amp;A</span>
                        </StickerButton>
                        <StickerButton
                          role="tab"
                          aria-selected={activeTab === 'summary'}
                          size="sm"
                          variant={activeTab === 'summary' ? 'secondary' : 'primary'}
                          onClick={() => setActiveTab('summary')}
                        >
                          <FileText className="w-4 h-4" aria-hidden="true" />
                          <span>Summary &amp; Audio</span>
                        </StickerButton>
                      </div>

                      {activeTab === 'timeline' && (
                        <TimelineStream
                          timeline={timeline}
                          currentTime={currentTime}
                          isPlaying={isPlaying}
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
                )}
              </div>
            </Section>
          </main>

          {/* 5. Brown Footer with Cream Links & Full-Width Cropped Orange Wordmark */}
          <footer className="w-full bg-ink text-cream surface-ink pt-14 overflow-hidden pb-24 md:pb-0">
            <div className="max-w-[1200px] mx-auto px-4 md:px-6 flex flex-col items-center text-center gap-6">
              <div className="flex flex-wrap items-center justify-center gap-6">
                <button
                  type="button"
                  onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
                  className="font-sans font-extrabold text-[16px] text-cream hover:underline decoration-[3px] underline-offset-4 cursor-pointer"
                >
                  Top
                </button>
                <button
                  type="button"
                  onClick={() => document.getElementById('storyline')?.scrollIntoView({ behavior: 'smooth' })}
                  className="font-sans font-extrabold text-[16px] text-cream hover:underline decoration-[3px] underline-offset-4 cursor-pointer"
                >
                  Storyline
                </button>
                <button
                  type="button"
                  onClick={() => document.getElementById('architecture')?.scrollIntoView({ behavior: 'smooth' })}
                  className="font-sans font-extrabold text-[16px] text-cream hover:underline decoration-[3px] underline-offset-4 cursor-pointer"
                >
                  Architecture
                </button>
                <button
                  type="button"
                  onClick={() => document.getElementById('studio-workspace')?.scrollIntoView({ behavior: 'smooth' })}
                  className="font-sans font-extrabold text-[16px] text-cream hover:underline decoration-[3px] underline-offset-4 cursor-pointer"
                >
                  Studio
                </button>
              </div>

              <div className="space-y-1.5 text-[14px] font-semibold text-cream">
                <p>Engineered with FastAPI • Pinecone Serverless • Gemini 2.5 • React 19 • Tailwind 4</p>
                <p>Warm Sticker Design • Studio Edition</p>
              </div>
            </div>

            <div
              className="w-full overflow-hidden pt-8 select-none [container-type:inline-size]"
              aria-hidden="true"
            >
              <p className="font-display text-paper text-center whitespace-nowrap leading-[0.8] text-[14.2cqw] -mb-[0.14em] tracking-tight">
                YouTube QnA
              </p>
            </div>
          </footer>
        </div>

        {/* Fixed Mobile Bottom Primary Sticker CTA (< 768px, full width minus 32px, safe-area padding) */}
        <div className="md:hidden fixed bottom-0 left-0 right-0 z-30 px-4 pb-[calc(12px+env(safe-area-inset-bottom))] pointer-events-none">
          <StickerButton
            variant="primary"
            onClick={handleAnalyzeFocus}
            className="w-full pointer-events-auto"
          >
            {videoId ? 'Analyze Another Video' : 'Analyze a Video'}
          </StickerButton>
        </div>
      </div>
    </MotionConfig>
  )
}

export default App
