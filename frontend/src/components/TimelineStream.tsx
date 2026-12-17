import React, { useState, useEffect, useRef, useMemo } from 'react'
import type { TimelineBeat } from '../types'
import { Search, X, Play, Crosshair } from 'lucide-react'

interface TimelineStreamProps {
  timeline: TimelineBeat[]
  currentTime: number
  onSeek: (seconds: number) => void
  isLoading: boolean
}

export const TimelineStream: React.FC<TimelineStreamProps> = ({
  timeline,
  currentTime,
  onSeek,
  isLoading,
}) => {
  const [searchQuery, setSearchQuery] = useState('')
  const [isAutoFollow, setIsAutoFollow] = useState(true)

  const containerRef = useRef<HTMLDivElement>(null)
  const beatElementsRef = useRef<Map<number, HTMLDivElement>>(new Map())

  const activeBeatIndex = useMemo(() => {
    if (!timeline.length) return -1
    let matched = -1
    for (let i = 0; i < timeline.length; i++) {
      if (timeline[i].start <= currentTime + 0.5) {
        matched = i
      } else {
        break
      }
    }
    return matched
  }, [timeline, currentTime])

  const filteredBeatsWithIndex = useMemo(() => {
    const list = timeline.map((beat, originalIndex) => ({ beat, originalIndex }))
    if (!searchQuery.trim()) return list
    const q = searchQuery.toLowerCase().trim()
    return list.filter(
      ({ beat }) =>
        beat.text.toLowerCase().includes(q) || beat.timestamp.includes(q)
    )
  }, [timeline, searchQuery])

  useEffect(() => {
    if (!isAutoFollow || activeBeatIndex < 0 || searchQuery) return

    const activeEl = beatElementsRef.current.get(activeBeatIndex)
    const container = containerRef.current
    if (!activeEl || !container) return
    // Keep auto-follow inside the transcript when a new video loads.
    const top = activeEl.offsetTop
    const bottom = top + activeEl.offsetHeight
    if (top < container.scrollTop || bottom > container.scrollTop + container.clientHeight) {
      container.scrollTo({ top: Math.max(0, top - 16), behavior: 'smooth' })
    }
  }, [activeBeatIndex, isAutoFollow, searchQuery])

  const handleUserScroll = () => {
    if (isAutoFollow) {
      setIsAutoFollow(false)
    }
  }

  const renderHighlightedText = (text: string, query: string) => {
    if (!query.trim()) return text
    const parts = text.split(new RegExp(`(${query.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')})`, 'gi'))
    return (
      <>
        {parts.map((part, i) =>
          part.toLowerCase() === query.toLowerCase() ? (
            <mark
              key={i}
              className="bg-sesame text-ink font-extrabold rounded-[4px] px-1 border-[2px] border-ink"
            >
              {part}
            </mark>
          ) : (
            part
          )
        )}
      </>
    )
  }

  return (
    <div className="flex flex-col h-full overflow-hidden">
      {/* Sticky Top Control Toolbar */}
      <div className="p-3 sm:p-4 border-b-[3px] border-ink bg-cream flex flex-wrap items-center justify-between gap-3 z-10">
        {/* Search input */}
        <div className="relative flex-1 min-w-[130px] flex items-center bg-cream border-[3px] border-ink rounded-[14px]">
          <Search
            className="w-4 h-4 ml-3 text-ink shrink-0 pointer-events-none"
            aria-hidden="true"
          />
          <label htmlFor="timeline-search-input" className="sr-only">
            Search dialogue and timestamps
          </label>
          <input
            id="timeline-search-input"
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search transcript"
            className="w-full min-w-0 px-2.5 py-2 bg-transparent text-[16px] text-ink placeholder:text-muted"
          />
          {searchQuery && (
            <button
              type="button"
              onClick={() => setSearchQuery('')}
              aria-label="Clear search"
              className="mr-1.5 p-1.5 rounded-[10px] border-[2px] border-ink bg-sesame text-ink hover:bg-paper cursor-pointer"
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          )}
        </div>

        {searchQuery ? (
          <span className="text-sm font-bold tabular-nums" role="status">
            {filteredBeatsWithIndex.length} matches
          </span>
        ) : (
          <button
            className="inline-flex items-center gap-1.5 px-2 py-2 text-sm font-bold rounded-lg hover:bg-sesame cursor-pointer aria-pressed:bg-ink aria-pressed:text-cream"
            aria-pressed={isAutoFollow}
            aria-label="Follow playback"
            onClick={() => setIsAutoFollow(!isAutoFollow)}
            title={isAutoFollow ? 'Pause auto-scroll' : 'Resume auto-scroll'}
          >
            <Crosshair size={16} aria-hidden="true" /> {isAutoFollow ? 'Following' : 'Follow'}
          </button>
        )}
      </div>

      {/* Loading Skeleton in Cream and Brown Tones */}
      {isLoading && (
        <div className="flex-1 p-6 space-y-5">
          {[1, 2, 3, 4, 5].map((i) => (
            <div key={i} className="flex gap-4 items-start">
              <div className="w-20 h-8 skeleton-bar rounded-[14px] shrink-0" />
              <div className="flex-1 space-y-2.5">
                <div className="h-5 skeleton-bar rounded-[10px] w-3/4" />
                <div className="h-4 skeleton-bar rounded-[10px] w-1/2" />
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Empty State */}
      {!isLoading && timeline.length === 0 && (
        <div className="flex-1 flex flex-col items-center justify-center p-8 text-center gap-4">
          <p className="font-display text-[26px] leading-tight text-ink">
            Transcript unavailable
          </p>
          <p className="text-[16px] leading-[1.6] text-muted max-w-sm">
            Try opening the video again or re-indexing its transcript.
          </p>
        </div>
      )}

      {/* Search has no matches */}
      {!isLoading && timeline.length > 0 && filteredBeatsWithIndex.length === 0 && (
        <div className="flex-1 flex flex-col items-center justify-center p-8 text-center gap-4">
          <p className="text-[18px] font-extrabold text-ink">
            No dialogue matching "{searchQuery}"
          </p>
        </div>
      )}

      {/* Scrollable Timeline Stream */}
      {!isLoading && filteredBeatsWithIndex.length > 0 && (
        <div
          ref={containerRef}
          onWheel={handleUserScroll}
          onTouchMove={handleUserScroll}
          className="flex-1 overflow-y-auto p-4 sm:p-6 space-y-3 relative"
        >
          {/* Vertical spine guide rail */}
          <div className="absolute left-[1.95rem] sm:left-[2.45rem] top-6 bottom-6 w-[3px] bg-ink pointer-events-none" />

          {filteredBeatsWithIndex.map(({ beat, originalIndex }) => {
            const isActive = originalIndex === activeBeatIndex

            return (
              <div
                key={beat.chunk_id || `beat-${originalIndex}`}
                ref={(el) => {
                  if (el) {
                    beatElementsRef.current.set(originalIndex, el)
                  } else {
                    beatElementsRef.current.delete(originalIndex)
                  }
                }}
                onClick={() => onSeek(beat.start)}
                className={`group relative flex flex-col sm:flex-row items-start gap-2 sm:gap-4 p-3 rounded-[14px] cursor-pointer transition-colors border-[3px] ${
                  isActive
                    ? 'bg-sesame border-ink shadow-[4px_4px_0_#2B1608]'
                    : 'bg-cream border-transparent hover:border-ink hover:bg-sesame'
                }`}
              >
                {/* Timestamp Chip & Active Dot */}
                <div className="flex items-center gap-2.5 shrink-0 pt-0.5">
                  <span
                    className={`w-3.5 h-3.5 rounded-[4px] border-[3px] border-ink shrink-0 ${
                      isActive ? 'bg-ink' : 'bg-cream'
                    }`}
                    aria-hidden="true"
                  />

                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation()
                      onSeek(beat.start)
                    }}
                    className={`px-2.5 py-1 rounded-[14px] border-[3px] border-ink text-[14px] font-extrabold tabular-nums flex items-center gap-1.5 cursor-pointer transition-colors ${
                      isActive
                        ? 'bg-ink text-cream'
                        : 'bg-sesame text-ink group-hover:bg-cream'
                    }`}
                  >
                    <Play
                      className={`w-3 h-3 ${isActive ? 'fill-cream text-cream' : 'fill-ink text-ink'}`}
                      aria-hidden="true"
                    />
                    <span>{beat.timestamp}</span>
                  </button>
                </div>

                {/* Beat Text Segment */}
                <div className="flex-1 min-w-0 wrap-anywhere">
                  <p
                    className={`text-[16px] leading-[1.6] ${
                      isActive ? 'text-ink font-extrabold' : 'text-muted font-normal group-hover:text-ink'
                    }`}
                  >
                    {renderHighlightedText(beat.text, searchQuery)}
                  </p>
                </div>
              </div>
            )
          })}
        </div>
      )}

    </div>
  )
}
