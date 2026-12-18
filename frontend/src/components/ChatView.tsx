import React, { useState, useRef, useEffect } from 'react'
import { SquarePen, MessageCircleQuestion, ArrowUp } from 'lucide-react'
import { videoRequest } from '../videos'
import type { ChatSession } from '../chatHistory'
import { MarkdownRenderer } from './MarkdownRenderer'
import { StickerLabel } from './StickerPrimitives'

interface ChatViewProps {
  session?: ChatSession
  readOnly: boolean
  onAddVideos: (links?: string) => void
  onSendMessage: (text: string) => void
  onSeek: (seconds: number) => void
  onNewChat: () => void
}

export const ChatView: React.FC<ChatViewProps> = ({
  session,
  readOnly,
  onAddVideos,
  onSendMessage,
  onSeek,
  onNewChat,
}) => {
  const messages = session?.messages ?? []
  const isStreaming = session?.streaming ?? false
  const streamingTokens = session?.tokens
  const streamingStatus = session?.status
  const [input, setInput] = useState('')
  const messagesRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const container = messagesRef.current
    if (container && messages.length) container.scrollTop = container.scrollHeight
  }, [messages, streamingTokens])

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    if (input.trim() && !isStreaming) {
      const links = videoRequest(input.trim())
      if (links !== null) onAddVideos(links)
      else onSendMessage(input.trim())
      setInput('')
    }
  }

  return (
    <div className="h-full flex flex-col">
      {readOnly ? (
        <p role="status" className="px-4 pt-3 text-sm">You can continue this chat when the video is ready.</p>
      ) : session && (
        <div className="flex justify-end px-4 pt-3 text-sm">
          <button
            className="flex shrink-0 items-center gap-1.5 font-extrabold hover:underline cursor-pointer py-1"
            onClick={onNewChat}
            title="Start a new chat and keep this one in History"
          >
            <SquarePen size={16} aria-hidden="true" /> New chat
          </button>
        </div>
      )}
      <div ref={messagesRef} className="flex-1 overflow-y-auto p-4 sm:p-5 space-y-4 wrap-anywhere">
        {!readOnly && messages.length === 0 && !isStreaming && (
          <div className="min-h-full flex flex-col items-center justify-center text-center gap-3 sm:gap-4">
            <MessageCircleQuestion className="fill-sesame -rotate-6 size-9 sm:size-12" size={48} aria-hidden="true" />
            <p className="font-display text-[clamp(22px,2.3vw,32px)] leading-tight text-balance">
              What would you like to know?
            </p>
            <div className="flex flex-col items-center gap-2">
              {['What are the key ideas?', 'What examples are used?'].map(suggestion => (
                <button
                  key={suggestion}
                  onClick={() => onSendMessage(suggestion)}
                  className="cursor-pointer rounded-xl border-2 border-ink px-3 py-2 text-sm sm:text-base font-semibold hover:bg-sesame"
                >
                  {suggestion}
                </button>
              ))}
            </div>
          </div>
        )}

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
                <MarkdownRenderer content={msg.text} onSeek={onSeek} />
              )}
            </div>
          </div>
        ))}

        {/* Live Streaming Response Bubble */}
        {isStreaming && (
          <div className="flex flex-col items-start">
            <div className="max-w-[88%] sm:max-w-[82%] rounded-[20px] border-[3px] border-ink bg-cream text-ink px-4 py-3 shadow-[4px_4px_0_#2B1608]">
              {streamingTokens ? (
                <>
                  <MarkdownRenderer content={streamingTokens} onSeek={onSeek} />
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
      <form hidden={readOnly} onSubmit={handleSubmit} className="p-3 sm:p-4 pt-1">
        <div className="flex items-center p-1 bg-cream border-[3px] border-ink rounded-[14px] shadow-[4px_4px_0_#2B1608]">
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
            disabled={isStreaming}
            placeholder={isStreaming ? 'Gemini is thinking...' : 'Ask about this video…'}
            className="flex-1 min-w-0 bg-transparent text-base text-ink placeholder:text-muted/70 px-2 sm:px-3 py-2.5 rounded-l-[11px]"
          />

          <button
            type="submit"
            disabled={!input.trim() || isStreaming}
            className="grid place-items-center size-10 rounded-[10px] bg-ink text-cream hover:text-sesame disabled:opacity-50 enabled:cursor-pointer"
            aria-label="Send"
          >
            <ArrowUp size={22} aria-hidden="true" />
          </button>
        </div>
      </form>
    </div>
  )
}
