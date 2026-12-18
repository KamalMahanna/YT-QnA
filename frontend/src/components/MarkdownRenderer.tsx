import React from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Play } from 'lucide-react'

interface MarkdownRendererProps {
  content: string
  onSeek: (seconds: number, videoNumber?: number) => void
  className?: string
}

function formatTimestampsToLinks(text: string): string {
  const regex = /\[(?:Video\s+(\d+)\s*[·,:-]\s*)?(\d{1,2}:\d{2}(?::\d{2})?)\](?:\([^)]*\))?/gi
  return text.replace(regex, (_match, number, ts) => {
    const parts = ts.split(':').map(Number)
    let sec = 0
    if (parts.length === 2) {
      sec = parts[0] * 60 + parts[1]
    } else if (parts.length === 3) {
      sec = parts[0] * 3600 + parts[1] * 60 + parts[2]
    }
    return number ? `[Video ${number} · ${ts}](#t=${sec}&v=${number})` : `[${ts}](#t=${sec})`
  })
}

export const MarkdownRenderer: React.FC<MarkdownRendererProps> = ({
  content,
  onSeek,
  className = '',
}) => {
  const processedContent = formatTimestampsToLinks(content)

  return (
    <div className={`text-[16px] md:text-[18px] leading-[1.6] text-ink font-normal ${className}`}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children }) => {
            if (href?.startsWith('#t=')) {
              const [seconds, number] = href.slice(3).split('&v=').map(Number)
              return (
                <button
                  type="button"
                  onClick={(e) => {
                    e.preventDefault()
                    e.stopPropagation()
                    onSeek(seconds, number)
                  }}
                  className="inline-flex items-center gap-1 mx-1 px-2.5 py-0.5 rounded-[14px] bg-sesame hover:bg-paper border-[2px] border-ink text-ink text-[14px] font-extrabold tabular-nums align-middle cursor-pointer select-none transition-colors"
                  title={`Jump to video at ${children}`}
                >
                  <Play className="w-3 h-3 fill-ink text-ink shrink-0" aria-hidden="true" />
                  <span>{children}</span>
                </button>
              )
            }
            return (
              <a
                href={href}
                target="_blank"
                rel="noopener noreferrer"
                className="text-ink font-extrabold underline decoration-[2px] underline-offset-4 hover:bg-sesame transition-colors"
              >
                {children}
              </a>
            )
          },
          h1: ({ children }) => (
            <h3 className="font-display text-[26px] leading-tight text-ink mt-4 mb-2">{children}</h3>
          ),
          h2: ({ children }) => (
            <h4 className="font-display text-[22px] leading-tight text-ink mt-4 mb-2">{children}</h4>
          ),
          h3: ({ children }) => (
            <h5 className="font-extrabold text-[18px] leading-snug text-ink mt-3 mb-1.5">{children}</h5>
          ),
          p: ({ children }) => (
            <p className="mb-3 last:mb-0 leading-[1.6] text-ink">{children}</p>
          ),
          ul: ({ children }) => (
            <ul className="list-disc pl-6 mb-3 space-y-1.5 text-ink">{children}</ul>
          ),
          ol: ({ children }) => (
            <ol className="list-decimal pl-6 mb-3 space-y-1.5 text-ink">{children}</ol>
          ),
          li: ({ children }) => <li className="text-ink leading-[1.6]">{children}</li>,
          strong: ({ children }) => (
            <strong className="font-extrabold text-ink">{children}</strong>
          ),
          em: ({ children }) => <em className="italic text-muted">{children}</em>,
          code: ({ children }) => (
            <code className="bg-sesame text-ink font-semibold text-[15px] px-1.5 py-0.5 rounded-[6px] border-[2px] border-ink">
              {children}
            </code>
          ),
          pre: ({ children }) => (
            <pre className="bg-ink text-cream border-[3px] border-ink p-4 rounded-[14px] overflow-x-auto my-3 text-[15px] font-semibold [&_code]:bg-transparent [&_code]:text-cream [&_code]:border-0 [&_code]:p-0">
              {children}
            </pre>
          ),
          blockquote: ({ children }) => (
            <blockquote className="border-l-[4px] border-ink pl-4 my-3 text-muted italic">
              {children}
            </blockquote>
          ),
        }}
      >
        {processedContent}
      </ReactMarkdown>
    </div>
  )
}
