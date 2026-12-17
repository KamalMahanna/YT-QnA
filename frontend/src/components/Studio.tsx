import { useState } from 'react'
import { KeyRound } from 'lucide-react'
import { StickerButton, StickerCard, StickerLabel } from './StickerPrimitives'
import { VideoInput, type VideoInputProps } from './VideoInput'
import { VideoList } from './VideoList'
import { VideoWorkspace } from './VideoWorkspace'
import type { useVideoQueue } from '../useVideoQueue'
import type { StudioTab } from '../types'

interface StudioProps {
  input: VideoInputProps
  queue: ReturnType<typeof useVideoQueue>
  activeTab: StudioTab
  setActiveTab: (tab: StudioTab) => void
  focusInput: () => void
}

export default function Studio({ input, queue, activeTab, setActiveTab, focusInput }: StudioProps) {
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

  return (
    <section id="studio-workspace" className="max-w-[1200px] mx-auto px-4 md:px-6 pt-6 pb-16 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <h1 className="font-display text-ink text-[clamp(38px,4.6vw,68px)] leading-none tracking-tight">
          Studio Environment
        </h1>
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

      <VideoInput {...input} inStudio />
      {queue.jobs.length === 0 ? (
        <StickerCard className="px-6 py-12 text-center space-y-3">
          <h2 className="font-display text-4xl">Add your first video</h2>
          <p className="max-w-lg mx-auto text-muted">
            Paste one or more YouTube links above. Each video has its own timeline, chat and audio summary.
          </p>
        </StickerCard>
      ) : (
        <VideoList
          jobs={queue.jobs}
          activeId={queue.active?.id}
          onSelect={queue.selectVideo}
          onRemove={queue.removeVideo}
          onRetry={job => queue.addVideos([job.id], job.force)}
        />
      )}

      {/* Keep background answers attached to their video. Only the active player is mounted. */}
      {queue.jobs.filter(job => job.status === 'ready').map(job => (
        <VideoWorkspace
          key={job.id}
          videoId={job.id}
          active={queue.active?.id === job.id}
          chunkCount={job.chunk_count}
          activeTab={activeTab}
          setActiveTab={setActiveTab}
          geminiApiKey={geminiApiKey}
          onAddVideos={links => {
            if (links) input.onSubmit(links, false)
            focusInput()
          }}
        />
      ))}
    </section>
  )
}
