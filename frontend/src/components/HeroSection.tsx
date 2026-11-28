import React from 'react'
import { motion, useReducedMotion } from 'motion/react'
import { X, Play, Clock, MessageSquare } from 'lucide-react'
import { StickerButton, StickerCard, StickerLabel } from './StickerPrimitives'

interface HeroSectionProps {
  url: string
  setUrl: (url: string) => void
  onProcess: (force: boolean) => void
  isProcessing: boolean
  forceReindex: boolean
  setForceReindex: (val: boolean) => void
}

const SAMPLE_VIDEOS = [
  {
    name: 'Karpathy: Intro to LLMs',
    url: 'https://www.youtube.com/watch?v=zjkBMFhNj_g',
  },
  {
    name: 'Veritasium: Math Paradox',
    url: 'https://www.youtube.com/watch?v=HeQX2HjkcNo',
  },
  {
    name: 'Jobs: iPhone Keynote 2007',
    url: 'https://www.youtube.com/watch?v=MnrJzXM7U6o',
  },
]

export const HeroSection: React.FC<HeroSectionProps> = ({
  url,
  setUrl,
  onProcess,
  isProcessing,
  forceReindex,
  setForceReindex,
}) => {
  const shouldReduce = useReducedMotion()

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    if (url.trim() && !isProcessing) {
      onProcess(forceReindex)
      document.getElementById('studio-workspace')?.scrollIntoView({ behavior: 'smooth' })
    }
  }

  const handleSelectSample = (sampleUrl: string) => {
    setUrl(sampleUrl)
    onProcess(false)
    document.getElementById('studio-workspace')?.scrollIntoView({ behavior: 'smooth' })
  }

  const scrollToStoryline = () => {
    document.getElementById('storyline')?.scrollIntoView({ behavior: 'smooth' })
  }

  const scrollToStudio = () => {
    document.getElementById('studio-workspace')?.scrollIntoView({ behavior: 'smooth' })
  }

  const handlePaste = async () => {
    try {
      const text = await navigator.clipboard.readText()
      if (text) {
        setUrl(text.trim())
      }
    } catch {
      // Clipboard permissions denied, ignore silently
    }
  }

  return (
    <section className="w-full min-h-[clamp(620px,86vh,920px)] bg-paper text-ink flex flex-col justify-between py-12 md:py-16">
      <div className="max-w-[1200px] mx-auto w-full px-4 md:px-6 flex flex-col items-center text-center gap-8">
        {/* Rotated Sesame Sticker Label + Heading + One Sentence + CTA Pair */}
        <div className="flex flex-col items-center gap-6 max-w-4xl">
          <StickerLabel rotate={-4} slapDelay={0.22} hoverStraighten>
            Studio Engine 2.0 • Pinecone Serverless
          </StickerLabel>

          <motion.div
            initial={shouldReduce ? false : { opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.35, ease: [0.16, 1, 0.3, 1] }}
            className="space-y-6"
          >
            <h1 className="font-display text-ink leading-[0.92] text-[clamp(52px,15vw,84px)] md:text-[clamp(60px,10vw,168px)] tracking-tight">
              Turn hours of video into instant intelligence.
            </h1>

            <p className="text-[18px] leading-[1.6] text-muted max-w-2xl mx-auto font-normal">
              Scroll-synchronized playhead tracking, conversational RAG with grounded citations, and executive voice briefings.
            </p>
          </motion.div>

          {/* Primary + Secondary Sticker Buttons side by side (full width stacked under 768px) */}
          <div className="flex flex-col md:flex-row items-stretch md:items-center justify-center gap-4 w-full md:w-auto">
            <StickerButton
              variant="primary"
              onClick={scrollToStudio}
              className="w-full md:w-auto"
            >
              Open Studio
            </StickerButton>
            <StickerButton
              variant="secondary"
              onClick={scrollToStoryline}
              className="w-full md:w-auto"
            >
              Explore Storyline
            </StickerButton>
          </div>
        </div>

        {/* Cream URL Input Bar with Attached Submit Button */}
        <div className="w-full max-w-2xl mx-auto space-y-4">
          <form
            onSubmit={handleSubmit}
            className="flex flex-col sm:flex-row items-stretch bg-cream border-[3px] border-ink rounded-[14px] shadow-[4px_4px_0_#2B1608]"
          >
            <div className="flex-1 flex items-center min-w-0 px-3 py-1.5">
              <label htmlFor="hero-url-input" className="sr-only">
                YouTube video URL
              </label>
              <input
                id="hero-url-input"
                type="text"
                value={url}
                onChange={(e) => setUrl(e.target.value)}
                placeholder="Paste any YouTube video link..."
                className="flex-1 min-w-0 bg-transparent text-[18px] text-ink placeholder:text-muted px-2 py-2 rounded-[10px]"
              />

              {url ? (
                <button
                  type="button"
                  onClick={() => setUrl('')}
                  className="p-2 rounded-[14px] border-[3px] border-ink bg-sesame text-ink hover:bg-paper transition-colors cursor-pointer shrink-0"
                  title="Clear input"
                  aria-label="Clear URL input"
                >
                  <X className="w-4 h-4" aria-hidden="true" />
                </button>
              ) : (
                <button
                  type="button"
                  onClick={handlePaste}
                  className="px-3 py-2 rounded-[14px] border-[3px] border-ink bg-sesame text-ink text-[14px] font-extrabold uppercase tracking-[0.06em] hover:bg-paper transition-colors cursor-pointer shrink-0"
                >
                  Paste
                </button>
              )}
            </div>

            <button
              type="submit"
              disabled={!url.trim() || isProcessing}
              className={`px-[28px] py-[16px] text-[18px] leading-none font-sans font-extrabold border-t-[3px] sm:border-t-0 sm:border-l-[3px] border-ink rounded-b-[11px] sm:rounded-bl-none sm:rounded-r-[11px] transition-colors shrink-0 ${
                url.trim() && !isProcessing
                  ? 'bg-ink text-cream hover:bg-muted cursor-pointer'
                  : 'bg-cream text-muted cursor-not-allowed'
              }`}
            >
              {isProcessing ? 'Indexing...' : 'Analyze'}
            </button>
          </form>

          {/* Curated Samples & Re-index Option */}
          <div className="flex flex-wrap items-center justify-center gap-2.5 pt-1">
            <span className="text-[14px] font-extrabold uppercase tracking-[0.06em] text-ink">
              Try a lecture:
            </span>
            {SAMPLE_VIDEOS.map((sample) => (
              <StickerButton
                key={sample.url}
                size="sm"
                variant="sesame"
                onClick={() => handleSelectSample(sample.url)}
                disabled={isProcessing}
              >
                {sample.name}
              </StickerButton>
            ))}

            <label className="inline-flex items-center gap-2 px-3 py-2 rounded-[14px] border-[3px] border-ink bg-cream text-ink text-[14px] font-extrabold uppercase tracking-[0.06em] cursor-pointer select-none">
              <input
                type="checkbox"
                checked={forceReindex}
                onChange={(e) => setForceReindex(e.target.checked)}
                className="w-4 h-4 accent-[#2B1608] cursor-pointer"
              />
              <span>Re-index</span>
            </label>
          </div>
        </div>

        {/* Cluster of Three Rotated Sticker Cards (-6deg, 3deg larger & overlapping, -2deg) */}
        <div className="w-full pt-4 pb-2 flex flex-col md:flex-row items-center justify-center">
          {/* Card 1: -6deg */}
          <StickerCard
            rotate={-6}
            slapDelay={0.30}
            hoverStraighten
            onClick={scrollToStudio}
            className="w-[70%] md:w-[31%] p-[6px] z-10 cursor-pointer text-left"
          >
            <div className="rounded-[14px] border-[3px] border-ink bg-cream p-4 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <StickerLabel tone="sesame" shadow={false}>
                  Playhead
                </StickerLabel>
                <span className="text-[14px] font-extrabold tabular-nums text-ink">
                  04:12
                </span>
              </div>
              <div className="aspect-video rounded-[14px] bg-ink border-[3px] border-ink flex flex-col items-center justify-center p-3 relative overflow-hidden">
                <div className="w-10 h-10 rounded-[14px] bg-paper border-[3px] border-ink flex items-center justify-center text-ink">
                  <Play className="w-5 h-5 fill-ink" aria-hidden="true" />
                </div>
                <div className="absolute bottom-2.5 left-2.5 right-2.5 h-2.5 bg-cream border-[2px] border-ink rounded-[6px] overflow-hidden">
                  <div className="w-1/3 h-full bg-paper" />
                </div>
              </div>
              <p className="text-[14px] font-extrabold text-ink leading-snug">
                0.25s live video tracking
              </p>
            </div>
          </StickerCard>

          {/* Card 2: 3deg, larger and overlapping */}
          <StickerCard
            rotate={3}
            slapDelay={0.38}
            hoverStraighten
            onClick={scrollToStudio}
            className="w-[70%] md:w-[38%] -mt-4 md:mt-0 md:-mx-4 p-[6px] z-20 cursor-pointer text-left"
          >
            <div className="rounded-[14px] border-[3px] border-ink bg-cream p-5 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <StickerLabel tone="sesame" shadow={false}>
                  <Clock className="w-4 h-4" aria-hidden="true" />
                  <span>Beat Sync</span>
                </StickerLabel>
                <StickerLabel tone="ink" shadow={false} tabularNums>
                  04:12
                </StickerLabel>
              </div>
              <div className="p-3.5 rounded-[14px] border-[3px] border-ink bg-sesame space-y-2">
                <p className="text-[16px] font-extrabold text-ink leading-snug">
                  "Transformers replace recurrent steps with attention..."
                </p>
              </div>
              <div className="p-3 rounded-[14px] border-[3px] border-ink bg-cream flex items-center gap-2.5">
                <span className="px-2 py-0.5 rounded-[8px] border-[2px] border-ink bg-sesame text-ink text-[14px] font-extrabold tabular-nums">
                  04:48
                </span>
                <span className="text-[14px] font-semibold text-muted truncate">
                  Multi-head self-attention scaling
                </span>
              </div>
            </div>
          </StickerCard>

          {/* Card 3: -2deg */}
          <StickerCard
            rotate={-2}
            slapDelay={0.46}
            hoverStraighten
            onClick={scrollToStudio}
            className="w-[70%] md:w-[31%] -mt-4 md:mt-0 p-[6px] z-10 cursor-pointer text-left"
          >
            <div className="rounded-[14px] border-[3px] border-ink bg-cream p-4 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <StickerLabel tone="sesame" shadow={false}>
                  <MessageSquare className="w-4 h-4" aria-hidden="true" />
                  <span>Cited Q&amp;A</span>
                </StickerLabel>
              </div>
              <div className="p-3 rounded-[14px] bg-ink text-cream text-[14px] font-semibold">
                How does attention scale?
              </div>
              <div className="p-3 rounded-[14px] border-[3px] border-ink bg-cream text-[14px] text-ink leading-snug space-y-2">
                <p>Self-attention maps every token directly across the window.</p>
                <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-[10px] border-[2px] border-ink bg-sesame text-ink text-[14px] font-extrabold tabular-nums">
                  <Play className="w-3 h-3 fill-ink" aria-hidden="true" />
                  04:12
                </span>
              </div>
            </div>
          </StickerCard>
        </div>
      </div>

      {/* Bottom Spec Bar */}
      <div className="max-w-[1200px] mx-auto w-full px-4 md:px-6 pt-8 mt-6 border-t-[3px] border-ink flex flex-col sm:flex-row items-center justify-between gap-4">
        <div className="flex flex-wrap items-center justify-center gap-3">
          <StickerLabel tone="sesame" shadow={false} tabularNums>
            0.25s Playhead Sync
          </StickerLabel>
          <StickerLabel tone="sesame" shadow={false} tabularNums>
            768-dim Matryoshka
          </StickerLabel>
          <StickerLabel tone="sesame" shadow={false}>
            Zero Hallucination
          </StickerLabel>
        </div>

        <StickerButton size="sm" variant="primary" onClick={scrollToStoryline}>
          Read Architecture
        </StickerButton>
      </div>
    </section>
  )
}
