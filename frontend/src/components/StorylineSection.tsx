import React from 'react'
import { Play, Volume2 } from 'lucide-react'
import { Section, StickerButton, StickerCard, StickerLabel } from './StickerPrimitives'

export const StorylineSection: React.FC = () => {
  const scrollToStudio = () => {
    document.getElementById('studio-workspace')?.scrollIntoView({ behavior: 'smooth' })
  }

  return (
    <>
      {/* Cream Band: The 4-Act Storyline */}
      <Section id="storyline" band="cream">
        <div className="space-y-12">
          <div className="text-center space-y-5 max-w-3xl mx-auto">
            <StickerLabel>The Architecture Storyline</StickerLabel>
            <h2 className="font-display text-ink text-[clamp(40px,5.4vw,84px)] leading-[0.98] tracking-tight">
              A four-act choreography of video intelligence.
            </h2>
            <p className="text-[18px] leading-[1.6] text-muted">
              How raw streaming video is ingested, vector-partitioned, scroll-synchronized, and synthesized into grounded answers.
            </p>
          </div>

          {/* 4 Act Sticker Cards */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
            {/* Act 01 */}
            <StickerCard hoverStraighten className="p-6 md:p-8 flex flex-col justify-between gap-6">
              <div className="space-y-4">
                <div className="flex items-center justify-between gap-3">
                  <div className="flex items-center gap-3">
                    <span className="w-12 h-12 rounded-full bg-ink text-paper font-display text-[26px] leading-none flex items-center justify-center shrink-0">
                      01
                    </span>
                    <span className="text-[14px] font-extrabold uppercase tracking-[0.06em] text-muted">
                      Ingestion
                    </span>
                  </div>
                  <StickerLabel shadow={false}>Single-Flight Mutex</StickerLabel>
                </div>

                <h3 className="font-display text-[30px] leading-[1.05] text-ink">
                  Zero-Stampede Neural Pipeline
                </h3>
                <p className="text-[18px] leading-[1.6] text-muted">
                  When 1,000 users paste a viral video link at once, standard backends crash. Our coordinator uses in-memory mutex locks to ensure only one worker processes the transcript while all other concurrent requests await the identical result.
                </p>
              </div>

              <div className="p-4 rounded-[14px] border-[3px] border-ink bg-ink text-cream space-y-3 text-[15px] font-semibold">
                <div className="flex items-center justify-between gap-2">
                  <span>YouTube Subtitles API</span>
                  <span className="px-2.5 py-1 rounded-[10px] bg-sesame text-ink text-[14px] font-extrabold uppercase tracking-[0.06em]">
                    Primary
                  </span>
                </div>
                <div className="h-[2px] bg-cream/30 w-full" />
                <div className="flex items-center justify-between gap-2">
                  <span>Groq Whisper (whisper-large-v3)</span>
                  <span className="px-2.5 py-1 rounded-[10px] bg-cream text-ink text-[14px] font-extrabold uppercase tracking-[0.06em]">
                    Fallback
                  </span>
                </div>
                <div className="h-[2px] bg-cream/30 w-full" />
                <div className="flex items-center justify-between gap-2">
                  <span className="tabular-nums">Matryoshka 768-dim Vectors</span>
                  <span className="px-2.5 py-1 rounded-[10px] bg-paper text-ink text-[14px] font-extrabold uppercase tracking-[0.06em]">
                    Pinecone
                  </span>
                </div>
              </div>
            </StickerCard>

            {/* Act 02 */}
            <StickerCard hoverStraighten className="p-6 md:p-8 flex flex-col justify-between gap-6">
              <div className="space-y-4">
                <div className="flex items-center justify-between gap-3">
                  <div className="flex items-center gap-3">
                    <span className="w-12 h-12 rounded-full bg-ink text-paper font-display text-[26px] leading-none flex items-center justify-center shrink-0">
                      02
                    </span>
                    <span className="text-[14px] font-extrabold uppercase tracking-[0.06em] text-muted">
                      Synchronization
                    </span>
                  </div>
                  <StickerLabel shadow={false} tabularNums>
                    250ms Polling Tick
                  </StickerLabel>
                </div>

                <h3 className="font-display text-[30px] leading-[1.05] text-ink">
                  The Scroll-Sync Engine
                </h3>
                <p className="text-[18px] leading-[1.6] text-muted">
                  The transcript stream and YouTube playhead dance in lockstep. As dialogue progresses, the active segment lights up and scrolls smoothly into center view. Touch or wheel gestures detach tracking instantly, with a one-click re-center compass.
                </p>
              </div>

              <div className="p-4 rounded-[14px] border-[3px] border-ink bg-cream space-y-2.5">
                <div className="flex items-center gap-3 p-2.5 rounded-[14px] bg-sesame border-[3px] border-ink">
                  <span className="px-2 py-0.5 rounded-[10px] bg-ink text-cream text-[14px] font-extrabold tabular-nums shrink-0">
                    10:02
                  </span>
                  <span className="text-[15px] font-extrabold text-ink truncate">
                    "We perform formal verification using TLA+..."
                  </span>
                </div>
                <div className="flex items-center gap-3 p-2.5 rounded-[14px] border-[3px] border-ink bg-cream">
                  <span className="px-2 py-0.5 rounded-[10px] bg-sesame border-[2px] border-ink text-ink text-[14px] font-extrabold tabular-nums shrink-0">
                    11:03
                  </span>
                  <span className="text-[15px] text-muted truncate">
                    "Checking for flickering or jittering in virtualization..."
                  </span>
                </div>
              </div>
            </StickerCard>

            {/* Act 03 */}
            <StickerCard hoverStraighten className="p-6 md:p-8 flex flex-col justify-between gap-6">
              <div className="space-y-4">
                <div className="flex items-center justify-between gap-3">
                  <div className="flex items-center gap-3">
                    <span className="w-12 h-12 rounded-full bg-ink text-paper font-display text-[26px] leading-none flex items-center justify-center shrink-0">
                      03
                    </span>
                    <span className="text-[14px] font-extrabold uppercase tracking-[0.06em] text-muted">
                      Grounding
                    </span>
                  </div>
                  <StickerLabel shadow={false}>Zero Citation Bloat</StickerLabel>
                </div>

                <h3 className="font-display text-[30px] leading-[1.05] text-ink">
                  Conversational RAG with Inline Chips
                </h3>
                <p className="text-[18px] leading-[1.6] text-muted">
                  No hallucinated sources or messy bottom drawers. Every factual assertion is embedded with clickable time stamps like{' '}
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-[10px] border-[2px] border-ink bg-sesame text-ink text-[14px] font-extrabold tabular-nums align-middle">
                    <Play className="w-3 h-3 fill-ink" aria-hidden="true" />
                    10:02
                  </span>
                  . Clicking any stamp instantly scrubs the video player directly to that second.
                </p>
              </div>

              <div className="p-4 rounded-[14px] border-[3px] border-ink bg-ink text-cream text-[16px] leading-[1.6]">
                <p>
                  "The distributed consensus protocol leverages Raft{' '}
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-[10px] border-[2px] border-ink bg-sesame text-ink text-[14px] font-extrabold tabular-nums align-middle">
                    <Play className="w-3 h-3 fill-ink" aria-hidden="true" />
                    04:32
                  </span>{' '}
                  to elect leaders within milliseconds."
                </p>
              </div>
            </StickerCard>

            {/* Act 04 */}
            <StickerCard hoverStraighten className="p-6 md:p-8 flex flex-col justify-between gap-6">
              <div className="space-y-4">
                <div className="flex items-center justify-between gap-3">
                  <div className="flex items-center gap-3">
                    <span className="w-12 h-12 rounded-full bg-ink text-paper font-display text-[26px] leading-none flex items-center justify-center shrink-0">
                      04
                    </span>
                    <span className="text-[14px] font-extrabold uppercase tracking-[0.06em] text-muted">
                      Synthesis
                    </span>
                  </div>
                  <StickerLabel shadow={false}>Gemini Audio TTS</StickerLabel>
                </div>

                <h3 className="font-display text-[30px] leading-[1.05] text-ink">
                  Executive Voice Briefings
                </h3>
                <p className="text-[18px] leading-[1.6] text-muted">
                  Long technical lectures, podcasts, or investor meetings synthesized into crisp executive takeaways. Hit "Generate Audio" to turn key insights into spoken voice briefings with native scrubbing controls.
                </p>
              </div>

              <div className="p-4 rounded-[14px] border-[3px] border-ink bg-sesame flex items-center justify-between gap-3">
                <div className="flex items-center gap-3">
                  <div className="w-10 h-10 rounded-[14px] bg-ink text-cream flex items-center justify-center shrink-0">
                    <Volume2 className="w-5 h-5" aria-hidden="true" />
                  </div>
                  <div>
                    <p className="text-[16px] font-extrabold text-ink leading-tight">
                      Executive Voice Overview
                    </p>
                    <p className="text-[14px] font-semibold text-muted tabular-nums">
                      Gemini 2.5 Audio • 1m 45s
                    </p>
                  </div>
                </div>
                <span className="text-[14px] font-extrabold uppercase tracking-[0.06em] text-ink tabular-nums">
                  24kHz PCM
                </span>
              </div>
            </StickerCard>
          </div>
        </div>
      </Section>

      {/* Orange Band: Production Stack Architecture */}
      <Section id="architecture" band="paper">
        <div className="space-y-10">
          <div className="flex flex-col md:flex-row md:items-end justify-between gap-6 border-b-[3px] border-ink pb-8">
            <div className="space-y-3 max-w-2xl">
              <StickerLabel>Production Stack</StickerLabel>
              <h2 className="font-display text-ink text-[clamp(40px,5.4vw,84px)] leading-[0.98] tracking-tight">
                Production Stack Architecture
              </h2>
              <p className="text-[18px] leading-[1.6] text-muted">
                Engineered for Render Free Tier (&lt;50MB RAM footprint) and universal vector caching.
              </p>
            </div>

            <StickerButton variant="primary" onClick={scrollToStudio} className="self-start md:self-auto">
              Launch Studio
            </StickerButton>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
            <StickerCard className="p-6 space-y-3">
              <StickerLabel shadow={false}>Vector Store</StickerLabel>
              <h3 className="font-sans font-extrabold text-[20px] text-ink">
                Pinecone Serverless
              </h3>
              <p className="text-[16px] leading-[1.6] text-muted">
                Global persistent vector index with isolated per-video namespaces and 768-dim Matryoshka embeddings.
              </p>
            </StickerCard>

            <StickerCard className="p-6 space-y-3">
              <StickerLabel shadow={false}>Web Service</StickerLabel>
              <h3 className="font-sans font-extrabold text-[20px] text-ink">
                FastAPI &amp; asyncio
              </h3>
              <p className="text-[16px] leading-[1.6] text-muted">
                Lightweight ASGI web service running on Python 3.13. SSE token streaming and offloaded thread pools.
              </p>
            </StickerCard>

            <StickerCard className="p-6 space-y-3">
              <StickerLabel shadow={false}>Transcription</StickerLabel>
              <h3 className="font-sans font-extrabold text-[20px] text-ink">
                Groq Whisper Fallback
              </h3>
              <p className="text-[16px] leading-[1.6] text-muted">
                Automatic fallback to whisper-large-v3 when videos have subtitles disabled or language barriers.
              </p>
            </StickerCard>

            <StickerCard className="p-6 space-y-3">
              <StickerLabel shadow={false}>Interface</StickerLabel>
              <h3 className="font-sans font-extrabold text-[20px] text-ink">
                React 19 &amp; Tailwind 4
              </h3>
              <p className="text-[16px] leading-[1.6] text-muted">
                Warm sticker design system, springy slap-on motion, and tidy high-contrast interactive controls.
              </p>
            </StickerCard>
          </div>
        </div>
      </Section>

      {/* Brown CTA Band with Cream Text & Orange Bagel Fat One Heading */}
      <Section band="ink">
        <div className="flex flex-col items-center text-center gap-6 py-4">
          <StickerLabel>Studio Ready</StickerLabel>
          <h2 className="font-display text-paper text-[clamp(40px,5.4vw,84px)] leading-[0.98] tracking-tight max-w-3xl">
            Ready to experience your video?
          </h2>
          <p className="text-[18px] leading-[1.6] text-cream max-w-xl">
            Scroll down into the Studio workspace below or paste a YouTube URL to begin neural analysis.
          </p>
          <StickerButton variant="primary" onClick={scrollToStudio}>
            Open Interactive Studio
          </StickerButton>
        </div>
      </Section>
    </>
  )
}
