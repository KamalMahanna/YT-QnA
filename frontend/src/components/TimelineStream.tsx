import React, { useState, useEffect, useRef, useMemo } from 'react'
import type { TimelineBeat } from '../types'
import { Search, X, Play, Compass, Crosshair } from 'lucide-react'
import { StickerButton, StickerCard, StickerLabel } from './StickerPrimitives'

interface TimelineStreamProps {
  timeline: TimelineBeat[]
  currentTime: number
  isPlaying?: boolean
  onSeek: (seconds: number) => void
  isLoading: boolean
}

export const TimelineStream: React.FC<TimelineStreamProps> = ({
  timeline,
  currentTime,
  isPlaying = false,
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
    if (!isAutoFollow || activeBeatIndex < 0) return

    const activeEl = beatElementsRef.current.get(activeBeatIndex)
    const container = containerRef.current
    if (!activeEl || !container) return
    // Keep auto-follow inside the transcript when a new video loads.
    const top = activeEl.offsetTop
    const bottom = top + activeEl.offsetHeight
    if (top < container.scrollTop || bottom > container.scrollTop + container.clientHeight) {
      container.scrollTo({ top: Math.max(0, top - 16), behavior: 'smooth' })
    }
  }, [activeBeatIndex, isAutoFollow])

  const handleUserScroll = () => {
    if (isAutoFollow) {
      setIsAutoFollow(false)
    }
  }

  const handleRecenter = () => {
    setIsAutoFollow(true)
    if (activeBeatIndex >= 0) {
      const activeEl = beatElementsRef.current.get(activeBeatIndex)
      if (activeEl) {
        activeEl.scrollIntoView({
          behavior: 'smooth',
          block: 'center',
        })
      }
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
    <StickerCard className="flex flex-col h-[650px] overflow-hidden relative">
      {/* Sticky Top Control Toolbar */}
      <div className="p-3 sm:p-4 border-b-[3px] border-ink bg-cream flex flex-wrap items-center justify-between gap-3 z-10">
        {/* Search input */}
        <div className="relative flex-1 min-w-[200px] flex items-center bg-cream border-[3px] border-ink rounded-[14px]">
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
            placeholder="Search dialogue & timestamps..."
            className="w-full px-2.5 py-2 bg-transparent text-[16px] text-ink placeholder:text-muted"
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

        {/* Status / Auto-scroll toggle controls */}
        <div className="flex flex-wrap items-center gap-2.5">
          {isPlaying && (
            <StickerLabel tone="sesame" shadow={false}>
              <Play className="w-3.5 h-3.5 fill-ink" aria-hidden="true" />
              <span>Playing</span>
            </StickerLabel>
          )}

          <span className="text-[14px] font-extrabold text-ink tabular-nums">
            {filteredBeatsWithIndex.length} / {timeline.length} beats
          </span>

          <StickerButton
            size="sm"
            variant={isAutoFollow ? 'secondary' : 'primary'}
            onClick={() => {
              if (!isAutoFollow) {
                handleRecenter()
              } else {
                setIsAutoFollow(false)
              }
            }}
            title={isAutoFollow ? 'Click to pause auto-follow' : 'Click to resume playhead auto-follow'}
          >
            <Crosshair className="w-4 h-4" aria-hidden="true" />
            <span>{isAutoFollow ? 'Auto-Sync' : 'Free Scroll'}</span>
          </StickerButton>
        </div>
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
          <StickerLabel shadow={false}>Transcript</StickerLabel>
          <p className="font-display text-[26px] leading-tight text-ink">
            No transcript beats available
          </p>
          <p className="text-[16px] leading-[1.6] text-muted max-w-sm">
            Once video processing finishes, chronological dialogue timestamps will appear here for scroll-synchronized scrubbing.
          </p>
        </div>
      )}

      {/* Search has no matches */}
      {!isLoading && timeline.length > 0 && filteredBeatsWithIndex.length === 0 && (
        <div className="flex-1 flex flex-col items-center justify-center p-8 text-center gap-4">
          <p className="text-[18px] font-extrabold text-ink">
            No dialogue matching "{searchQuery}"
          </p>
          <StickerButton size="sm" variant="sesame" onClick={() => setSearchQuery('')}>
            Clear filter
          </StickerButton>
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
                className={`group relative flex items-start gap-3.5 sm:gap-4 p-3.5 rounded-[14px] cursor-pointer transition-colors border-[3px] ${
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
                <div className="flex-1 min-w-0">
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

      {/* Detached Auto-Follow Floating Re-center Sticker */}
      {!isAutoFollow && activeBeatIndex >= 0 && (
        <div className="absolute bottom-4 left-1/2 -translate-x-1/2 z-20 pointer-events-auto">
          <StickerButton size="sm" variant="secondary" onClick={handleRecenter}>
            <Compass className="w-4 h-4" aria-hidden="true" />
            <span>Re-center Playhead</span>
          </StickerButton>
        </div>
      )}
    </StickerCard>
  )
}
