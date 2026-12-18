import { Gauge } from 'lucide-react'
import type { ChatMessage } from '../types'
import { videoTitle } from '../videos'

export function AnswerDetails({ message, onSeek }: {
  message: ChatMessage
  onSeek: (seconds: number, videoId?: string) => void
}) {
  if (message.cached) return <p className="mt-3 text-xs font-bold">Cached answer · No chunks sent this turn</p>
  if (!message.sources) return null
  const count = message.sources.length
  return (
    <details className="mt-3 border-t-2 border-ink/20 pt-2 text-sm">
      <summary className="font-extrabold cursor-pointer">
        {count} {count === 1 ? 'chunk' : 'chunks'} sent to the model
      </summary>
      <ol className="divide-y-2 divide-ink/15">
        {message.sources.map(source => (
          <li key={source.source_idx} className="py-3 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 font-bold">
              <span>#{source.source_idx} · Video {source.video_number}</span>
              <button type="button" onClick={() => onSeek(source.start, source.video_id)}
                className="rounded-lg px-2 py-0.5 border-2 border-ink bg-sesame hover:bg-paper cursor-pointer">
                {source.timestamp}
              </button>
            </div>
            {source.video_id && <p className="font-semibold">{videoTitle(source.video_id) || source.video_id}</p>}
            <p className="whitespace-pre-wrap leading-relaxed">{source.text ?? source.snippet}</p>
          </li>
        ))}
      </ol>
    </details>
  )
}

export function ContextUsage({ messages, streaming }: { messages: ChatMessage[], streaming: boolean }) {
  const latest = messages.at(-1)
  const prompt = latest?.usage?.prompt_token_count
  const answers = messages.filter(message => message.role === 'model' && !message.cached)
  const recorded = answers.filter(message => message.usage?.prompt_token_count != null)
  const input = recorded.reduce((sum, message) => sum + (message.usage?.prompt_token_count ?? 0), 0)
  const total = recorded.every(message => message.usage?.total_token_count != null)
    ? recorded.reduce((sum, message) => sum + (message.usage?.total_token_count ?? 0), 0)
    : null

  return (
    <details className="shrink-0 mx-1 text-xs tabular-nums">
      <summary title="Latest prompt and chat totals"
        className="list-none flex items-center gap-1 cursor-pointer rounded-lg p-1.5 hover:bg-sesame">
        <Gauge size={16} aria-hidden="true" />
        <span className="font-bold">
          {streaming ? '…' : latest?.cached ? 'Cached' : prompt?.toLocaleString() ?? '—'}
          {!latest?.cached && <span className="block text-[10px]">input tokens</span>}
        </span>
      </summary>
      <div className="absolute bottom-full right-0 mb-3 z-10 w-72 max-w-full rounded-xl border-2 border-ink bg-cream shadow-hard p-3 space-y-1 text-sm">
        <p className="font-extrabold">Latest prompt</p>
        {streaming ? <p>Waiting for usage…</p> : latest?.cached ? <p>Cached answer. No generation request.</p> :
          prompt == null ? <p>{latest ? 'Token usage unavailable for this answer.' : 'Usage appears after your first answer.'}</p> :
          <p>{prompt.toLocaleString()} input tokens including history and retrieved context.</p>}
        {recorded.length > 0 && (
          <div className="border-t-2 border-ink/20 pt-2 mt-2">
            <p className="font-extrabold">Chat totals</p>
            <p>Input · {input.toLocaleString()} tokens</p>
            {total != null && <p>Total · {total.toLocaleString()} tokens</p>}
            <p className="mt-1 text-xs">Counts repeated history each time it was sent. Excludes separate summary requests.</p>
            {recorded.length < answers.length && <p className="mt-1 text-xs">Some answers have no recorded usage and are excluded.</p>}
          </div>
        )}
      </div>
    </details>
  )
}
