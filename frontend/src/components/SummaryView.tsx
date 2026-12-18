import React from 'react'
import { Sparkles, RefreshCw, AlertCircle } from 'lucide-react'
import { AudioPlayer } from './AudioPlayer'
import { MarkdownRenderer } from './MarkdownRenderer'

interface SummaryViewProps {
  summary: string | null
  isLoadingSummary: boolean
  summaryError?: string | null
  onGenerateSummary: (force: boolean) => void
  audioBlob: Blob | null
  isLoadingAudio: boolean
  audioError?: string | null
  onFetchAudio: () => void
  onSeek?: (seconds: number) => void
}

export const SummaryView = React.memo(function SummaryView({
  summary,
  isLoadingSummary,
  summaryError = null,
  onGenerateSummary,
  audioBlob,
  isLoadingAudio,
  audioError = null,
  onFetchAudio,
  onSeek = () => {},
}: SummaryViewProps) {
  return (
    <section aria-label="Video summary" className="space-y-4">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-4 pb-4 border-b-2 border-ink/20">
        <h2 className="flex items-center gap-2 font-display text-2xl mr-auto">
          <Sparkles size={22} className="fill-sesame" aria-hidden="true" />
          Summary
        </h2>
        {summary && !isLoadingSummary && (
          <>
            <button
              className="grid place-items-center size-10 rounded-xl cursor-pointer hover:bg-sesame disabled:opacity-50"
              aria-label="Regenerate summary"
              title="Regenerate summary"
              onClick={() => onGenerateSummary(true)}
              disabled={isLoadingAudio}
            >
              <RefreshCw size={18} aria-hidden="true" />
            </button>
            <AudioPlayer audioBlob={audioBlob} isLoading={isLoadingAudio} onFetchAudio={onFetchAudio} />
          </>
        )}
      </div>
      {(summaryError || audioError) && (
        <div role="alert" className="flex items-center gap-3 p-3 rounded-xl border-2 border-ink bg-sesame text-base font-semibold">
          <AlertCircle className="size-5 shrink-0" aria-hidden="true" />
          <span className="flex-1">{summaryError || audioError}</span>
          {!summary && (
            <button className="underline font-bold cursor-pointer" onClick={() => onGenerateSummary(false)}>
              Retry
            </button>
          )}
        </div>
      )}
      {summary ? (
        <>
          {isLoadingSummary && <p role="status" className="font-bold">Updating summary…</p>}
          <MarkdownRenderer content={summary} onSeek={onSeek} />
        </>
      ) : !summaryError && (
        <div role="status" className="space-y-3 py-2">
          <p className="font-bold">Writing your summary…</p>
          <div className="h-5 skeleton-bar rounded-xl w-3/4" />
          <div className="h-5 skeleton-bar rounded-xl" />
          <div className="h-5 skeleton-bar rounded-xl w-5/6" />
        </div>
      )}
    </section>
  )
})
