import React from 'react'
import { Sparkles, RefreshCw, AlertCircle } from 'lucide-react'
import { AudioPlayer } from './AudioPlayer'
import { MarkdownRenderer } from './MarkdownRenderer'
import { StickerButton, StickerCard } from './StickerPrimitives'

interface SummaryViewProps {
  summary: string | null
  isLoadingSummary: boolean
  summaryError?: string | null
  onGenerateSummary: (force?: boolean) => void
  audioBlob: Blob | null
  isLoadingAudio: boolean
  audioError?: string | null
  onFetchAudio: () => void
  onSeek?: (seconds: number) => void
}

export const SummaryView: React.FC<SummaryViewProps> = ({
  summary,
  isLoadingSummary,
  summaryError = null,
  onGenerateSummary,
  audioBlob,
  isLoadingAudio,
  audioError = null,
  onFetchAudio,
  onSeek = () => {},
}) => {
  return (
    <div className="flex flex-col gap-5 w-full">
      {/* Audio Player Card */}
      {summary && (
        <AudioPlayer
          audioBlob={audioBlob}
          isLoading={isLoadingAudio}
          onFetchAudio={onFetchAudio}
        />
      )}

      {audioError && (
        <StickerCard className="p-4 flex items-center gap-3 bg-sesame">
          <AlertCircle className="w-5 h-5 text-ink shrink-0" aria-hidden="true" />
          <p className="text-[16px] font-extrabold text-ink leading-snug">{audioError}</p>
        </StickerCard>
      )}

      {/* Summary Content Card */}
      <StickerCard className="p-6">
        <div className="flex items-center justify-between gap-3 mb-5 pb-4 border-b-[3px] border-ink">
          <div className="flex items-center gap-2.5">
            <Sparkles className="w-5 h-5 text-ink shrink-0" aria-hidden="true" />
            <h3 className="font-display text-[26px] leading-none text-ink">
              Executive Summary
            </h3>
          </div>

          {summary && !isLoadingSummary && (
            <StickerButton
              size="sm"
              variant="sesame"
              onClick={() => onGenerateSummary(true)}
            >
              <RefreshCw className="w-4 h-4" aria-hidden="true" />
              <span>Regenerate</span>
            </StickerButton>
          )}
        </div>

        {summaryError && (
          <div className="mb-4 p-4 rounded-[14px] border-[3px] border-ink bg-sesame flex items-center gap-3">
            <AlertCircle className="w-5 h-5 text-ink shrink-0" aria-hidden="true" />
            <p className="text-[16px] font-extrabold text-ink leading-snug">{summaryError}</p>
          </div>
        )}

        {isLoadingSummary ? (
          <div className="space-y-3 py-2" aria-label="Generating summary">
            <div className="h-5 skeleton-bar rounded-[10px] w-3/4" />
            <div className="h-5 skeleton-bar rounded-[10px] w-full" />
            <div className="h-5 skeleton-bar rounded-[10px] w-5/6" />
            <div className="h-5 skeleton-bar rounded-[10px] w-2/3" />
          </div>
        ) : summary ? (
          <MarkdownRenderer content={summary} onSeek={onSeek} />
        ) : (
          <div className="flex flex-col items-center justify-center py-8 text-center gap-4">
            <p className="text-[18px] leading-[1.6] text-muted max-w-md">
              Generate a concise AI summary of this video's key insights.
            </p>
            <StickerButton variant="primary" onClick={() => onGenerateSummary(false)}>
              Generate Summary
            </StickerButton>
          </div>
        )}
      </StickerCard>
    </div>
  )
}
