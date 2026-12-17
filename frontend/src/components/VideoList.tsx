import { useLayoutEffect, useRef } from 'react'
import { CircleAlert, Clock, LoaderCircle, Play, X } from 'lucide-react'
import type { VideoJob } from '../videos'

interface VideoListProps {
  jobs: VideoJob[]
  activeId?: string
  onSelect: (id: string) => void
  onRetry: (job: VideoJob) => void
  onRemove: (id: string) => void
}

const statusText = { queued: 'Queued', processing: 'Indexing…', ready: 'Ready', failed: 'Failed' }
const statusIcon = { queued: Clock, processing: LoaderCircle, ready: Play, failed: CircleAlert }

export function VideoList({ jobs, activeId, onSelect, onRetry, onRemove }: VideoListProps) {
  const ready = jobs.filter(job => job.status === 'ready').length
  const listRef = useRef<HTMLUListElement>(null)
  const selectedRef = useRef<HTMLLIElement>(null)
  const previousCount = useRef(jobs.length)

  useLayoutEffect(() => {
    const list = listRef.current
    const selected = selectedRef.current
    if (!list) return
    if (jobs.length > previousCount.current) {
      list.scrollTop = list.scrollHeight
    } else if (selected) {
      const top = selected.offsetTop - 4
      const bottom = selected.offsetTop + selected.offsetHeight + 6
      if (top < list.scrollTop) list.scrollTop = top
      else if (bottom > list.scrollTop + list.clientHeight) list.scrollTop = bottom - list.clientHeight
    }
    previousCount.current = jobs.length
  }, [activeId, jobs.length])

  return (
    <section aria-label="Studio videos" className="space-y-3">
      <div className="flex items-center justify-between gap-3">
        <h2 className="font-extrabold text-xl">Your videos</h2>
        <span role="status" className="text-sm font-bold">{ready} of {jobs.length} ready</span>
      </div>
      <ul ref={listRef} className="relative flex flex-wrap gap-3 max-h-60 overflow-y-auto p-1 pb-2">
        {jobs.map((job, index) => {
          const selected = job.id === activeId
          const Icon = statusIcon[job.status]
          return (
            <li
              key={job.id}
              ref={selected ? selectedRef : null}
              className={`flex items-center gap-2 rounded-[14px] border-[3px] border-ink pr-2 shadow-hard-sm w-full sm:w-auto ${
                selected ? 'bg-ink text-cream' : 'bg-cream text-ink'
              }`}
            >
              <button
                type="button"
                aria-pressed={selected}
                disabled={job.status !== 'ready'}
                onClick={() => onSelect(job.id)}
                className="flex flex-1 items-center gap-3 text-left p-2 rounded-[10px] enabled:cursor-pointer enabled:hover:underline"
              >
                <span className="relative flex items-center justify-center w-16 shrink-0 aspect-video bg-sesame text-ink rounded-lg overflow-hidden">
                  <Icon size={18} className={job.status === 'processing' ? 'motion-safe:animate-spin' : ''} />
                  {job.status === 'ready' && (
                    <img
                      alt=""
                      src={`https://i.ytimg.com/vi/${job.id}/mqdefault.jpg`}
                      onError={event => event.currentTarget.hidden = true}
                      className="absolute inset-0 w-full h-full object-cover"
                    />
                  )}
                </span>
                <span className="text-sm font-extrabold">
                  <span className="block">Video {index + 1} · {selected ? 'Selected' : statusText[job.status]}</span>
                  <span className="font-mono text-xs">{job.id}</span>
                </span>
              </button>
              <button
                type="button"
                aria-label={`Remove ${job.id} from Studio`}
                title="Remove from Studio"
                onClick={() => onRemove(job.id)}
                className="p-2 rounded-lg cursor-pointer hover:bg-sesame hover:text-ink"
              >
                <X size={16} />
              </button>
            </li>
          )
        })}
      </ul>
      {jobs.filter(job => job.status === 'failed').map(job => (
        <div key={job.id} role="alert" className="flex items-center justify-between gap-3 rounded-[14px] border-[3px] border-ink p-3 bg-sesame text-base">
          <p className="wrap-anywhere"><strong>{job.id}</strong> · {job.error}</p>
          <button type="button" onClick={() => onRetry(job)} className="cursor-pointer font-extrabold underline">Retry</button>
        </div>
      ))}
    </section>
  )
}
