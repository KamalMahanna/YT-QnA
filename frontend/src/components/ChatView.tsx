import React, { useState, useRef, useEffect } from 'react'
import { ArrowUp } from 'lucide-react'
import { videoRequest } from '../videos'
import type { ChatSession } from '../chatHistory'
import { AnswerDetails, ContextUsage } from './AnswerDetails'
import { MarkdownRenderer } from './MarkdownRenderer'
import { StickerLabel } from './StickerPrimitives'

interface ChatViewProps {
  detailed: boolean
  children: React.ReactNode
  sourceCount: number
  session?: ChatSession
  onAddVideos: (links?: string) => void
  onSendMessage: (text: string) => void
  onSeek: (seconds: number, videoId?: string) => void
}

export const ChatView: React.FC<ChatViewProps> = ({
  detailed,
  children,
  sourceCount,
  session,
  onAddVideos,
  onSendMessage,
  onSeek,
}) => {
  const messages = session?.messages ?? []
  const isStreaming = session?.streaming ?? false
  const streamingTokens = session?.tokens
  const streamingStatus = session?.status
  const [input, setInput] = useState('')
  function citation(ids?: string[]) {
    return (seconds: number, number?: number) => {
      const id = number ? ids?.[number - 1] : ids?.find(Boolean)
      if (!ids || id) onSeek(seconds, id)
    }
  }
  const messagesRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    setInput('')
  }, [session?.id])

  useEffect(() => {
    // A late summary can push an already visible answer below the viewport.
    const container = messagesRef.current
    if (container) container.scrollTop = session?.messages.length ? container.scrollHeight : 0
  }, [session?.messages, streamingTokens])

  const summaries = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const container = messagesRef.current
    if (!container || !summaries.current || !session) return
    let atBottom = true
    const track = () => { atBottom = container.scrollHeight - container.clientHeight - container.scrollTop < 8 }
    const observer = new ResizeObserver(() => {
      if (atBottom) container.scrollTop = container.scrollHeight
    })
    observer.observe(summaries.current)
    container.addEventListener('scroll', track)
    return () => {
      observer.disconnect()
      container.removeEventListener('scroll', track)
    }
  }, [session?.id])

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    if (sourceCount && input.trim() && !isStreaming) {
      const links = videoRequest(input.trim())
      if (links !== null) onAddVideos(links)
      else onSendMessage(input.trim())
      setInput('')
    }
  }

  return (
    <section aria-label="Video chat" className="h-full flex flex-col">
      <div ref={messagesRef} className="flex-1 overflow-y-auto p-4 sm:p-5 space-y-4 wrap-anywhere">
        <div ref={summaries} className="space-y-5" onPlayCapture={event => {
          event.currentTarget.querySelectorAll('audio').forEach(player => {
            if (player !== event.target) player.pause()
          })
        }}>
          {children}
        </div>

        {messages.map((msg) => (
          <div
            key={msg.id}
            className={`flex flex-col ${msg.role === 'user' ? 'items-end' : 'items-start'}`}
          >
            <div
              className={`max-w-[88%] sm:max-w-[82%] rounded-[20px] border-[3px] border-ink px-4 py-3 shadow-[4px_4px_0_#2B1608] ${
                msg.role === 'user'
                  ? 'bg-ink text-cream font-semibold text-[18px] leading-[1.6]'
                  : 'bg-cream text-ink'
              }`}
            >
              {msg.role === 'user' ? (
                <div className="whitespace-pre-wrap">{msg.text}</div>
              ) : (
                <>
                  <MarkdownRenderer content={msg.text} onSeek={citation(msg.sourceIds ?? session?.videoIds)} />
                  {detailed && <AnswerDetails message={msg} onSeek={onSeek} />}
                </>
              )}
            </div>
            {detailed && msg.role === 'model' && msg.usage?.candidates_token_count != null && (
              <p className="mt-2 px-1 text-xs font-bold text-muted tabular-nums">
                {msg.usage.candidates_token_count.toLocaleString()} output tokens
              </p>
            )}
          </div>
        ))}

        {/* Live Streaming Response Bubble */}
        {isStreaming && (
          <div className="flex flex-col items-start">
            <div className="max-w-[88%] sm:max-w-[82%] rounded-[20px] border-[3px] border-ink bg-cream text-ink px-4 py-3 shadow-[4px_4px_0_#2B1608]">
              {streamingTokens ? (
                <>
                  <MarkdownRenderer content={streamingTokens} onSeek={citation(messages.at(-1)?.sourceIds)} />
                  <span
                    className="inline-block w-2.5 h-5 ml-1 bg-ink animate-stepped-blink align-middle"
                    aria-hidden="true"
                  />
                </>
              ) : streamingStatus ? (
                <div className="space-y-2 py-1" role="status" aria-live="polite">
                  <div className="flex items-center gap-2">
                    <StickerLabel tone="sesame" shadow={false}>
                      Retrying
                    </StickerLabel>
                    <span className="w-2.5 h-2.5 rounded-[4px] bg-ink animate-stepped-blink" aria-hidden="true" />
                  </div>
                  <p className="text-[16px] font-extrabold text-ink leading-snug">
                    {streamingStatus}
                  </p>
                </div>
              ) : (
                <div className="flex items-center gap-2 py-1 px-1" aria-label="Gemini is thinking">
                  <span className="w-3 h-3 rounded-[4px] bg-ink animate-stepped-blink" />
                  <span className="w-3 h-3 rounded-[4px] bg-ink animate-stepped-blink [animation-delay:0.25s]" />
                  <span className="w-3 h-3 rounded-[4px] bg-ink animate-stepped-blink [animation-delay:0.5s]" />
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Bottom Attached Input Bar */}
      <form onSubmit={handleSubmit} className="p-3 sm:p-4 pt-1">
        <div className="relative flex items-center p-1 bg-cream border-[3px] border-ink rounded-[14px] shadow-[4px_4px_0_#2B1608]">
          <label htmlFor="chat-query-input" className="sr-only">
            Ask a question about this video
          </label>
          <input
            id="chat-query-input"
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onPaste={event => {
              const text = event.clipboardData.getData('text')
              if (!input && text.includes('\n')) {
                event.preventDefault()
                setInput(text.replace(/\s+/g, ' ').trim())
              }
            }}
            disabled={isStreaming || !sourceCount}
            placeholder={isStreaming ? 'Gemini is thinking...' : !sourceCount ? 'Select a video to ask questions' : sourceCount === 1 ? 'Ask about one video…' : `Ask about ${sourceCount} videos…`}
            className="flex-1 min-w-0 bg-transparent text-base text-ink placeholder:text-muted/70 px-2 sm:px-3 py-2.5 rounded-l-[11px]"
          />

          {detailed && <ContextUsage messages={messages} streaming={isStreaming} />}
          <button
            type="submit"
            disabled={!input.trim() || isStreaming || !sourceCount}
            className="grid place-items-center size-10 rounded-[10px] bg-ink text-cream hover:text-sesame disabled:opacity-50 enabled:cursor-pointer"
            aria-label="Send"
          >
            <ArrowUp size={22} aria-hidden="true" />
          </button>
        </div>
      </form>
    </section>
  )
}
