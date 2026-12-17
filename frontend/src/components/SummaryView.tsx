import React from 'react'
import { Sparkles, RefreshCw, AlertCircle } from 'lucide-react'
import { AudioPlayer } from './AudioPlayer'
import { MarkdownRenderer } from './MarkdownRenderer'
import { StickerButton } from './StickerPrimitives'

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
    <div className="h-full overflow-y-auto p-4 sm:p-6 flex flex-col gap-5">
      {summary && !isLoadingSummary && (
        <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b-2 border-ink/20">
          <AudioPlayer audioBlob={audioBlob} isLoading={isLoadingAudio} onFetchAudio={onFetchAudio} />
          <button
            className="flex items-center gap-1.5 font-bold text-sm cursor-pointer hover:underline disabled:opacity-50"
            onClick={() => onGenerateSummary(true)}
            disabled={isLoadingAudio}
          >
            <RefreshCw size={15} aria-hidden="true" />
            Regenerate
          </button>
        </div>
      )}
      {(summaryError || audioError) && (
        <div role="alert" className="flex items-center gap-3 p-3 rounded-xl border-2 border-ink bg-sesame text-base font-semibold">
          <AlertCircle className="size-5 shrink-0" aria-hidden="true" />
          {summaryError || audioError}
        </div>
      )}
      {isLoadingSummary ? (
        <div role="status" className="space-y-3 py-2">
          <p className="font-bold">Writing your summary…</p>
          <div className="h-5 skeleton-bar rounded-xl w-3/4" />
          <div className="h-5 skeleton-bar rounded-xl" />
          <div className="h-5 skeleton-bar rounded-xl w-5/6" />
        </div>
      ) : summary ? (
        <MarkdownRenderer content={summary} onSeek={onSeek} className="wrap-anywhere" />
      ) : (
        <div className="flex flex-col items-center gap-4 m-auto text-center">
          <Sparkles size={40} className="fill-sesame" aria-hidden="true" />
          <p className="font-display text-2xl leading-tight">Get the main points</p>
          <p className="text-base">Read a short summary or listen to it aloud.</p>
          <StickerButton variant="sesame" onClick={() => onGenerateSummary(false)}>
            Generate summary
          </StickerButton>
        </div>
      )}
    </div>
  )
}
