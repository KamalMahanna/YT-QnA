import React, { useState, useRef, useEffect } from 'react'
import { Trash2, Bot, Plus } from 'lucide-react'
import { videoRequest } from '../videos'
import type { ChatMessage } from '../types'
import { MarkdownRenderer } from './MarkdownRenderer'
import { StickerButton, StickerCard, StickerLabel } from './StickerPrimitives'

interface ChatViewProps {
  messages: ChatMessage[]
  onAddVideos: (links?: string) => void
  onSendMessage: (text: string) => void
  isStreaming: boolean
  streamingTokens: string
  streamingStatus?: string | null
  onSeek: (seconds: number) => void
  onClearHistory: () => void
}

export const ChatView: React.FC<ChatViewProps> = ({
  messages,
  onAddVideos,
  onSendMessage,
  isStreaming,
  streamingTokens,
  streamingStatus = null,
  onSeek,
  onClearHistory,
}) => {
  const [input, setInput] = useState('')
  const messagesRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const container = messagesRef.current
    if (container) container.scrollTop = container.scrollHeight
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
    <StickerCard className="flex flex-col h-[540px] sm:h-[600px] lg:h-[640px] w-full overflow-hidden">
      {/* Header with Clear Action */}
      <div className="flex items-center justify-between px-4 py-3 border-b-[3px] border-ink bg-cream">
        <div className="flex items-center gap-2.5">
          <Bot className="w-5 h-5 text-ink" aria-hidden="true" />
          <span className="text-[18px] font-extrabold text-ink tracking-tight">
            Video chat
          </span>
        </div>
        <StickerButton size="sm" variant="sesame" onClick={() => onAddVideos()} className="ml-auto mr-2">
          <Plus size={16} aria-hidden="true" />
          Add video
        </StickerButton>
        {messages.length > 0 && (
          <StickerButton
            size="sm"
            variant="primary"
            onClick={onClearHistory}
            disabled={isStreaming}
            title="Clear conversation"
          >
            <Trash2 className="w-4 h-4" aria-hidden="true" />
            <span className="hidden sm:inline">Clear Chat</span>
          </StickerButton>
        )}
      </div>

      {/* Messages Scroll Area */}
      <div ref={messagesRef} className="flex-1 overflow-y-auto p-4 sm:p-5 space-y-4 bg-cream">
        {messages.length === 0 && !isStreaming && (
          <div className="h-full flex flex-col items-center justify-center text-center p-4 sm:p-6 gap-4">
            <StickerLabel shadow={false}>Grounded RAG</StickerLabel>
            <p className="font-display text-[28px] leading-tight text-ink">
              Ask anything about this video
            </p>
            <p className="text-[16px] leading-[1.6] text-muted max-w-md">
              Ask about the selected video or paste YouTube links to add more videos.
            </p>

            <div className="flex flex-wrap gap-2.5 justify-center mt-2 max-w-lg">
              {[
                'What are the core conclusions?',
                'Explain the main argument in detail',
                'What was discussed in the beginning?',
              ].map((suggestion) => (
                <StickerButton
                  key={suggestion}
                  size="sm"
                  variant="sesame"
                  onClick={() => onSendMessage(suggestion)}
                >
                  {suggestion}
                </StickerButton>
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
      <form onSubmit={handleSubmit} className="p-3 sm:p-4 bg-cream border-t-[3px] border-ink">
        <div className="flex items-stretch bg-cream border-[3px] border-ink rounded-[14px] shadow-[4px_4px_0_#2B1608]">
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
            placeholder={isStreaming ? 'Gemini is thinking...' : 'Ask a question about this video...'}
            className="flex-1 min-w-0 bg-transparent text-[18px] text-ink placeholder:text-muted px-4 py-3 rounded-l-[11px]"
          />

          <button
            type="submit"
            disabled={!input.trim() || isStreaming}
            className={`px-6 py-3 text-[16px] font-extrabold border-l-[3px] border-ink rounded-r-[11px] transition-colors shrink-0 ${
              input.trim() && !isStreaming
                ? 'bg-ink text-cream hover:bg-muted cursor-pointer'
                : 'bg-cream text-muted cursor-not-allowed'
            }`}
            title="Send query"
          >
            Send
          </button>
        </div>
      </form>
    </StickerCard>
  )
}
