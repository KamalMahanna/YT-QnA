import { useLayoutEffect, useRef, useState } from 'react'
import { ChevronDown, CircleAlert, Clock, LoaderCircle, Play, Plus, X } from 'lucide-react'
import { videoTitle, type VideoJob } from '../videos'
import { StickerButton } from './StickerPrimitives'

interface VideoListProps {
  jobs: VideoJob[]
  excluded: string[]
  onToggle: (id: string) => void
  activeId?: string
  onSelect: (id: string) => void
  onRetry: (job: VideoJob) => void
  onRemove: (id: string) => void
  onAdd: () => void
}

function Thumbnail({ id }: { id: string }) {
  return (
    <span className="relative grid place-items-center w-16 sm:w-20 aspect-video shrink-0 rounded-lg overflow-hidden bg-sesame text-ink">
      <Play size={16} fill="currentColor" aria-hidden="true" />
      <img
        alt=""
        src={`https://i.ytimg.com/vi/${id}/mqdefault.jpg`}
        onError={event => event.currentTarget.hidden = true}
        className="absolute inset-0 w-full h-full object-cover"
      />
    </span>
  )
}

export function RecentVideos({ ids, onSelect }: { ids: string[], onSelect: (id: string) => void }) {
  return (
    <section className="mt-8">
      <h3 className="flex items-center gap-2 font-extrabold text-base">
        <Clock size={17} aria-hidden="true" /> Recent videos
      </h3>
      <ul className="mt-2 max-h-64 overflow-y-auto">
        {ids.map(id => (
          <li key={id}>
            <button
              className="w-full flex items-center gap-3 p-2 text-left text-base font-bold hover:bg-sesame rounded-xl cursor-pointer"
              onClick={() => onSelect(id)}
            >
              <Thumbnail id={id} /><span className="truncate">{videoTitle(id) || `youtu.be/${id}`}</span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  )
}

export function VideoList({ jobs, excluded, onToggle, activeId, onSelect, onRetry, onRemove, onAdd }: VideoListProps) {
  const listRef = useRef<HTMLUListElement>(null)
  const selectedRef = useRef<HTMLLIElement>(null)
  const [expanded, setExpanded] = useState(false)
  const ready = jobs.filter(job => job.status === 'ready').length
  const failed = jobs.filter(job => job.status === 'failed')
  const activeIndex = jobs.findIndex(job => job.id === activeId)
  const status = failed.length ? `${failed.length} failed` : `${ready} of ${jobs.length} ready`

  useLayoutEffect(() => {
    const list = listRef.current
    const target = selectedRef.current
    if (!list || !target) return
    const top = target.offsetTop
    if (top < list.scrollTop || top + target.offsetHeight > list.scrollTop + list.clientHeight) {
      list.scrollTop = top - 4
    }
  }, [activeId, expanded])

  return (
    <section aria-label="Studio videos" className="order-2 min-w-0 lg:col-start-1 lg:row-start-2">
      <div className="flex justify-between items-center gap-3">
        <h2 className={`font-display text-[24px] sm:text-[28px] leading-tight ${activeId ? 'hidden lg:block' : ''}`}>
          Videos <span role="status" className="font-sans font-bold text-sm align-middle">
            {ready === jobs.length ? `(${jobs.length})` : `· ${status}`}
          </span>
        </h2>
        {activeId && (
          <button
            aria-label={`Switch videos. Video ${activeIndex + 1} of ${jobs.length}. ${videoTitle(activeId) || activeId}`}
            aria-controls="video-list"
            aria-expanded={expanded}
            onClick={() => setExpanded(!expanded)}
            className="lg:hidden flex items-center justify-between flex-1 min-w-0 gap-1 rounded-[14px] border-[3px] border-ink bg-cream px-3 py-2 text-left cursor-pointer"
          >
            <span className="min-w-0">
              <span className="block text-xs font-bold" role="status">
                {ready === jobs.length ? `Video ${activeIndex + 1} of ${jobs.length}` : status}
              </span>
              <span className="block text-sm font-extrabold truncate">{videoTitle(activeId) || activeId}</span>
            </span>
            <ChevronDown size={17} className={`shrink-0 ${expanded ? 'rotate-180' : ''}`} aria-hidden="true" />
          </button>
        )}
        <StickerButton size="sm" variant="sesame" className="shrink-0" onClick={onAdd}>
          <Plus size={17} aria-hidden="true" /> Add videos
        </StickerButton>
      </div>
      <ul
        id="video-list"
        ref={listRef}
        className={`relative gap-2 overflow-y-auto mt-3 pr-1 pb-1 max-h-80 lg:max-h-[clamp(200px,33dvh,440px)] ${
          activeId && !expanded ? 'hidden lg:grid' : 'grid'
        }`}
      >
        {jobs.map((job, index) => {
          const selected = job.id === activeId
          const name = job.title || videoTitle(job.id) || `Video ${index + 1} · ${job.id}`
          return (
            <li
              key={job.id}
              ref={selected ? selectedRef : null}
              className={`min-w-0 flex items-center rounded-[14px] border-[3px] border-ink pr-1.5 ${
                selected ? 'bg-ink text-cream' : 'bg-cream'
              }`}
            >
              {job.status === 'ready' && (ready > 1 || excluded.includes(job.id)) && (
                <label className="pl-3 pr-1 py-3 cursor-pointer" title="Use this video in answers">
                  <input type="checkbox" aria-label={`Include video ${index + 1} in answers`}
                    className="block size-4 cursor-pointer accent-sesame"
                    checked={!excluded.includes(job.id)} onChange={() => onToggle(job.id)} />
                </label>
              )}
              <button
                type="button"
                title={name}
                aria-pressed={selected}
                disabled={job.status !== 'ready'}
                onClick={() => {
                  onSelect(job.id)
                  setExpanded(false)
                }}
                className="flex flex-1 min-w-0 gap-3 items-center text-left p-2 rounded-[10px] enabled:cursor-pointer enabled:hover:underline"
              >
                <Thumbnail id={job.id} />
                <span className="min-w-0 font-bold text-sm sm:text-base">
                  <span className="block truncate">{jobs.length > 1 && !name.startsWith('Video ') ? `${index + 1}. ` : ''}{name}</span>
                  {job.status === 'processing' && <span className="flex items-center gap-1.5 text-sm"><LoaderCircle size={14} className="motion-safe:animate-spin" />Preparing transcript…</span>}
                  {job.status === 'queued' && <span className="text-sm">Queued</span>}
                  {job.status === 'failed' && <span className="flex items-center gap-1 text-sm"><CircleAlert size={14} />Failed</span>}
                </span>
              </button>
              {job.status === 'failed' && (
                <button type="button" onClick={() => onRetry(job)} className="cursor-pointer text-sm font-extrabold underline p-2">
                  Retry
                </button>
              )}
              <button
                type="button"
                aria-label={`Remove ${name} from Studio`}
                title="Remove from Studio"
                onClick={() => onRemove(job.id)}
                className="p-2 rounded-lg cursor-pointer hover:bg-sesame hover:text-ink"
              >
                <X size={17} />
              </button>
            </li>
          )
        })}
      </ul>
      {failed.map(job => (
        <p key={job.id} role="alert" className="mt-2 text-sm wrap-anywhere">
          <strong>{videoTitle(job.id) || job.id}</strong> · {job.error}
          {activeId && !expanded && <span className="lg:hidden"> Open the video list to retry.</span>}
        </p>
      ))}
    </section>
  )
}
