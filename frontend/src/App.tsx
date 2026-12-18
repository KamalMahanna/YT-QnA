import { lazy, Suspense, useEffect, useState } from 'react'
import { MotionConfig } from 'motion/react'
import { ChatHistory } from './components/ChatHistory'
import { useChatHistory } from './useChatHistory'
import type { StudioTab } from './types'
import { Navbar } from './components/Navbar'
import { HeroSection } from './components/HeroSection'
import { StorylineSection } from './components/StorylineSection'
import { useNavigation } from './navigation'
import { useVideoQueue } from './useVideoQueue'
import { BACKEND_URL, parseVideos } from './videos'

const Studio = lazy(() => import('./components/Studio'))

export function App() {
  const { inStudio, navigate } = useNavigation()
  const queue = useVideoQueue()
  const chats = useChatHistory()
  const [historyOpen, setHistoryOpen] = useState(false)
  const [activeTab, setActiveTab] = useState<StudioTab>('chat')
  const openHistory = () => setHistoryOpen(true)
  const [draft, setDraft] = useState('')
  const [error, setError] = useState('')
  const [connected, setConnected] = useState(false)

  // Wake the server while the user is entering links.
  useEffect(() => {
    const controller = new AbortController()
    const checkHealth = async () => {
      try {
        const res = await fetch(`${BACKEND_URL}/api/health`, { signal: controller.signal })
        setConnected(res.ok)
      } catch {
        if (!controller.signal.aborted) setConnected(false)
      }
    }
    checkHealth()
    const interval = setInterval(checkHealth, 15000)
    return () => {
      controller.abort()
      clearInterval(interval)
    }
  }, [])

  const input = {
    value: draft,
    error,
    onChange: (value: string) => {
      setDraft(value)
      setError('')
    },
    onSubmit: (value: string, force: boolean) => {
      const { ids, invalid } = parseVideos(value)
      setError(invalid.length || !ids.length
        ? 'Check the links in the field. Use YouTube video links or 11-character video IDs.'
        : '')
      setDraft(invalid.join('\n'))
      if (!ids.length) return false
      if (inStudio) {
        queue.addVideos(ids, force)
      } else {
        queue.startAnalysis(ids, force)
        chats.startNew(ids)
        setActiveTab('chat')
        navigate('/studio')
      }
      return !invalid.length
    },
  }

  return (
    <MotionConfig reducedMotion="user">
      <div className="min-h-dvh bg-paper text-ink selection:bg-sesame selection:text-ink">
        {inStudio ? (
          <Suspense fallback={<p role="status" className="p-6">Opening Studio…</p>}>
            <Studio
              input={input}
              chats={chats}
              openHistory={openHistory}
              activeTab={activeTab}
              setActiveTab={setActiveTab}
              queue={queue}
              connected={connected}
              navigate={navigate}
            />
          </Suspense>
        ) : (
          <>
            <Navbar
              navigate={navigate}
              hasVideos={queue.jobs.length > 0}
              openHistory={chats.sessions.length ? openHistory : undefined}
            />
            <main>
              <HeroSection input={input} />
              <StorylineSection />
            </main>
          </>
        )}
        {historyOpen && (
          <ChatHistory
            sessions={chats.sessions}
            onClose={() => setHistoryOpen(false)}
            onRemove={chats.remove}
            onResume={session => {
              chats.select(session.videoId, session.id)
              queue.restoreVideo(session.videoId)
              setHistoryOpen(false)
              setActiveTab('chat')
              if (!inStudio) navigate('/studio')
            }}
          />
        )}
      </div>
    </MotionConfig>
  )
}

export default App
