import React, { lazy, Suspense, useEffect, useState } from 'react'
import { MotionConfig } from 'motion/react'
import { Navbar } from './components/Navbar'
import { Sidebar } from './components/Sidebar'
import { HeroSection } from './components/HeroSection'
import { StorylineSection } from './components/StorylineSection'
import { StickerButton } from './components/StickerPrimitives'
import { useNavigation, type Navigate } from './navigation'
import { useVideoQueue } from './useVideoQueue'
import { BACKEND_URL, parseVideos } from './videos'
import type { StudioTab } from './types'

const Studio = lazy(() => import('./components/Studio'))

export const App: React.FC = () => {
  const { inStudio, navigate } = useNavigation()
  const queue = useVideoQueue()
  const [activeTab, setActiveTab] = useState<StudioTab>('timeline')
  const [draft, setDraft] = useState('')
  const [error, setError] = useState('')
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState(() =>
    window.matchMedia('(max-width: 767px)').matches || localStorage.getItem('yt_sidebar_collapsed') === 'true'
  )
  const [backendStatus, setBackendStatus] = useState<'connected' | 'waking' | 'error'>('waking')

  // Health check on mount (wake up Render backend)
  useEffect(() => {
    let isMounted = true

    const checkHealth = async () => {
      try {
        const res = await fetch(`${BACKEND_URL}/api/health`)
        if (res.ok && isMounted) {
          setBackendStatus('connected')
        } else if (isMounted) {
          setBackendStatus('waking')
        }
      } catch {
        if (isMounted) setBackendStatus('waking')
      }
    }

    checkHealth()
    const interval = setInterval(checkHealth, 15000)
    return () => {
      isMounted = false
      clearInterval(interval)
    }
  }, [])

  const go: Navigate = destination => {
    if (window.matchMedia('(max-width: 767px)').matches) setIsSidebarCollapsed(true)
    navigate(destination)
  }
  const openStudio = () => go('/studio')
  const toggleSidebar = (collapsed: boolean) => {
    setIsSidebarCollapsed(collapsed)
    if (window.matchMedia('(min-width: 768px)').matches) {
      localStorage.setItem('yt_sidebar_collapsed', String(collapsed))
    }
  }

  const input = {
    value: draft,
    error,
    onChange: (value: string) => {
      setDraft(value)
      setError('')
    },
    onSubmit: (value: string, force: boolean) => {
      const { ids, invalid } = parseVideos(value)
      setError(invalid.length || !ids.length ? 'Check the remaining links. Use YouTube video URLs or 11-character video IDs.' : '')
      setDraft(invalid.join('\n'))
      if (!ids.length) return
      queue.addVideos(ids, force, !inStudio)
      if (!inStudio) openStudio()
    },
  }

  const focusInput = () => {
    const input = document.getElementById('hero-url-input')
    input?.focus({ preventScroll: true })
    input?.scrollIntoView({ block: 'center' })
  }

  return (
    <MotionConfig reducedMotion="user">
      <div className="min-h-screen flex font-sans bg-paper text-ink selection:bg-sesame selection:text-ink">
        <Sidebar
          navigate={go}
          isCollapsed={isSidebarCollapsed}
          setIsCollapsed={toggleSidebar}
          activeTab={inStudio ? activeTab : null}
          setActiveTab={setActiveTab}
          videoId={inStudio ? queue.active?.id ?? null : null}
          recentVideos={queue.recentVideos}
          onSelectVideo={id => {
            queue.addVideos([id], false, true)
            openStudio()
          }}
        />

        {/* Main Content Area pushed over by sidebar on desktop */}
        <div
          className={`flex-1 flex flex-col min-w-0 transition-[padding-left] duration-200 ease-out motion-reduce:transition-none ${
            isSidebarCollapsed ? 'md:pl-16' : 'md:pl-64'
          }`}
        >
          <Navbar
            navigate={go}
            inStudio={inStudio}
            backendStatus={backendStatus}
            onToggleSidebar={() => toggleSidebar(!isSidebarCollapsed)}
            onAnalyzeAction={focusInput}
          />

          <main className="flex-1">
            {inStudio ? (
              <Suspense fallback={<p role="status" className="p-6">Opening Studio…</p>}>
                <Studio
                  input={input}
                  queue={queue}
                  activeTab={activeTab}
                  setActiveTab={setActiveTab}
                  focusInput={focusInput}
                />
              </Suspense>
            ) : (
              <>
                <HeroSection input={input} openStudio={openStudio} />
                <StorylineSection openStudio={openStudio} />
              </>
            )}
          </main>

          {/* Brown Footer with Cream Links & Full-Width Cropped Orange Wordmark */}
          <footer className="w-full bg-ink text-cream surface-ink pt-14 overflow-hidden pb-24 md:pb-0">
            <div className="max-w-[1200px] mx-auto px-4 md:px-6 flex flex-col items-center text-center gap-6">
              <div className="flex flex-wrap items-center justify-center gap-6">
                <button
                  type="button"
                  onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
                  className="font-sans font-extrabold text-[16px] text-cream hover:underline decoration-[3px] underline-offset-4 cursor-pointer"
                >
                  Top
                </button>
                <button
                  type="button"
                  onClick={() => go('/#storyline')}
                  className="font-sans font-extrabold text-[16px] text-cream hover:underline decoration-[3px] underline-offset-4 cursor-pointer"
                >
                  Storyline
                </button>
                <button
                  type="button"
                  onClick={() => go('/#architecture')}
                  className="font-sans font-extrabold text-[16px] text-cream hover:underline decoration-[3px] underline-offset-4 cursor-pointer"
                >
                  Architecture
                </button>
                <button
                  type="button"
                  onClick={openStudio}
                  className="font-sans font-extrabold text-[16px] text-cream hover:underline decoration-[3px] underline-offset-4 cursor-pointer"
                >
                  Studio
                </button>
              </div>

              <div className="space-y-1.5 text-[14px] font-semibold text-cream">
                <p>Engineered with FastAPI • Pinecone Serverless • Gemini 2.5 • React 19 • Tailwind 4</p>
                <p>Warm Sticker Design • Studio Edition</p>
              </div>
            </div>

            <div
              className="w-full overflow-hidden pt-8 select-none [container-type:inline-size]"
              aria-hidden="true"
            >
              <p className="font-display text-paper text-center whitespace-nowrap leading-[0.8] text-[14.2cqw] -mb-[0.14em] tracking-tight">
                YouTube QnA
              </p>
            </div>
          </footer>
        </div>

        {/* Fixed Mobile Bottom Primary Sticker CTA (< 768px, full width minus 32px, safe-area padding) */}
        {!inStudio && (
          <div className="md:hidden fixed bottom-0 left-0 right-0 z-30 px-4 pb-[calc(12px+env(safe-area-inset-bottom))] pointer-events-none">
            <StickerButton
              variant="primary"
              onClick={focusInput}
              className="w-full pointer-events-auto"
            >
              Analyze videos
            </StickerButton>
          </div>
        )}
      </div>
    </MotionConfig>
  )
}

export default App
