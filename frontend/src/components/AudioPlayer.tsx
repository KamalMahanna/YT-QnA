import React, { useEffect, useRef, useState } from 'react'
import { Play, Pause } from 'lucide-react'
import { StickerButton, StickerCard } from './StickerPrimitives'

interface AudioPlayerProps {
  audioBlob: Blob | null
  isLoading: boolean
  onFetchAudio: () => void
}

export const AudioPlayer: React.FC<AudioPlayerProps> = ({
  audioBlob,
  isLoading,
  onFetchAudio,
}) => {
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const [isPlaying, setIsPlaying] = useState(false)
  const [currentTime, setCurrentTime] = useState(0)
  const [duration, setDuration] = useState(0)
  const [playbackRate, setPlaybackRate] = useState(1)
  const [audioUrl, setAudioUrl] = useState<string | null>(null)

  useEffect(() => {
    if (audioBlob) {
      const url = URL.createObjectURL(audioBlob)
      setAudioUrl(url)
      return () => URL.revokeObjectURL(url)
    } else {
      setAudioUrl(null)
    }
  }, [audioBlob])

  const togglePlay = () => {
    if (!audioUrl) {
      onFetchAudio()
      return
    }

    if (!audioRef.current) return

    if (isPlaying) {
      audioRef.current.pause()
      setIsPlaying(false)
    } else {
      audioRef.current.play()
      setIsPlaying(true)
    }
  }

  const handleTimeUpdate = () => {
    if (audioRef.current) {
      setCurrentTime(audioRef.current.currentTime)
    }
  }

  const handleLoadedMetadata = () => {
    if (audioRef.current) {
      setDuration(audioRef.current.duration)
    }
  }

  const handleSeek = (e: React.ChangeEvent<HTMLInputElement>) => {
    const time = parseFloat(e.target.value)
    setCurrentTime(time)
    if (audioRef.current) {
      audioRef.current.currentTime = time
    }
  }

  const cycleSpeed = () => {
    const speeds = [1, 1.25, 1.5, 2]
    const nextSpeed = speeds[(speeds.indexOf(playbackRate) + 1) % speeds.length]
    setPlaybackRate(nextSpeed)
    if (audioRef.current) {
      audioRef.current.playbackRate = nextSpeed
    }
  }

  const formatSec = (sec: number) => {
    const mins = Math.floor(sec / 60)
    const secs = Math.floor(sec % 60)
    return `${mins}:${secs < 10 ? '0' : ''}${secs}`
  }

  return (
    <StickerCard className="w-full p-4 flex flex-col gap-2">
      {audioUrl && (
        <audio
          ref={audioRef}
          src={audioUrl}
          onTimeUpdate={handleTimeUpdate}
          onLoadedMetadata={handleLoadedMetadata}
          onEnded={() => setIsPlaying(false)}
        />
      )}

      <div className="flex items-center justify-between gap-3">
        {/* Play / Fetch Audio Sticker Button */}
        <StickerButton
          size="sm"
          variant="secondary"
          onClick={togglePlay}
          disabled={isLoading}
          aria-label={isLoading ? 'Loading audio summary' : isPlaying ? 'Pause audio' : 'Play audio summary'}
          className="px-4 py-3 shrink-0"
        >
          {isLoading ? (
            <span className="animate-stepped-blink">•••</span>
          ) : isPlaying ? (
            <Pause className="w-4 h-4 fill-cream" aria-hidden="true" />
          ) : (
            <Play className="w-4 h-4 fill-cream" aria-hidden="true" />
          )}
        </StickerButton>

        {/* Scrub bar & Timeline */}
        <div className="flex-1 flex flex-col justify-center gap-1.5 min-w-0">
          <div className="flex justify-between items-center gap-2 text-[14px] font-extrabold text-ink">
            <span className="truncate">
              {isLoading
                ? 'Generating voice briefing...'
                : audioUrl
                ? 'Gemini Voice Summary'
                : 'Listen to Audio Summary'}
            </span>
            <span className="tabular-nums shrink-0">
              {formatSec(currentTime)} / {formatSec(duration)}
            </span>
          </div>

          <input
            type="range"
            min="0"
            max={duration || 100}
            value={currentTime}
            onChange={handleSeek}
            disabled={!audioUrl}
            aria-label="Audio summary playback position"
            className="w-full h-3 bg-sesame border-[2px] border-ink rounded-[8px] appearance-none cursor-pointer accent-[#2B1608] disabled:bg-cream disabled:cursor-not-allowed"
          />
        </div>

        {/* Speed button */}
        {audioUrl && (
          <StickerButton
            size="sm"
            variant="sesame"
            onClick={cycleSpeed}
            className="tabular-nums shrink-0"
          >
            {playbackRate}x
          </StickerButton>
        )}
      </div>
    </StickerCard>
  )
}
