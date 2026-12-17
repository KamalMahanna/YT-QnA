import { useEffect, useRef, useState, type ReactNode } from 'react'
import { Eye, EyeOff, X } from 'lucide-react'
import { Navbar } from './Navbar'
import { StickerButton } from './StickerPrimitives'
import { VideoInput, type VideoInputProps } from './VideoInput'
import { RecentVideos, VideoList } from './VideoList'
import { VideoWorkspace } from './VideoWorkspace'
import type { Navigate } from '../navigation'
import type { useVideoQueue } from '../useVideoQueue'
import type { StudioTab } from '../types'

interface StudioProps {
  input: VideoInputProps
  queue: ReturnType<typeof useVideoQueue>
  connected: boolean
  navigate: Navigate
}

function StudioDialog({ title, onClose, children }: {
  title: string
  onClose: () => void
  children: ReactNode
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = ref.current!
    dialog.showModal()
    dialog.querySelector<HTMLElement>('textarea, input')?.focus()
    return () => dialog.close()
  }, [])

  return (
    <dialog
      ref={ref}
      aria-labelledby="dialog-title"
      onCancel={onClose}
      className="m-auto p-5 sm:p-8 max-h-[90dvh] w-[min(94vw,680px)] bg-cream text-ink border-[3px] border-ink rounded-[24px] shadow-hard backdrop:bg-ink/60"
    >
      <div className="flex items-center justify-between gap-2 mb-6">
        <h2 id="dialog-title" className="font-display text-3xl">{title}</h2>
        <button onClick={onClose} aria-label="Close" className="p-2 rounded-lg hover:bg-sesame cursor-pointer">
          <X size={22} />
        </button>
      </div>
      {children}
    </dialog>
  )
}

function SettingsForm({ apiKey, save, connected }: {
  apiKey: string
  save: (key: string) => void
  connected: boolean
}) {
  const [draft, setDraft] = useState(apiKey)
  const [show, setShow] = useState(false)

  return (
    <form className="space-y-4 text-base" onSubmit={event => {
      event.preventDefault()
      save(draft.trim())
    }}>
      <label htmlFor="byok-gemini-input" className="font-extrabold">Personal Gemini API key (optional)</label>
      <p>Use your own quota for chat, summaries and audio. Your key is saved only for this browser session.</p>
      <div className="flex items-center rounded-xl border-[3px] border-ink focus-within:ring-4 ring-sesame">
        <input
          id="byok-gemini-input"
          type={show ? 'text' : 'password'}
          value={draft}
          onChange={event => setDraft(event.target.value)}
          placeholder="Gemini API key"
          className="px-3 py-2.5 min-w-0 flex-1 rounded-lg focus-visible:outline-none! focus-visible:shadow-none!"
        />
        <button type="button" onClick={() => setShow(!show)} aria-label={show ? 'Hide key' : 'Show key'} className="cursor-pointer p-3">
          {show ? <EyeOff size={18} /> : <Eye size={18} />}
        </button>
      </div>
      <div className="flex flex-wrap justify-end gap-4 items-center pt-1">
        {apiKey && <button type="button" onClick={() => save('')} className="cursor-pointer underline font-bold">Use server key</button>}
        <StickerButton type="submit" variant="secondary" size="sm">Save settings</StickerButton>
      </div>
      <p className="border-t-2 border-ink/20 pt-4 text-sm">Server {connected ? 'connected' : 'connecting…'}</p>
    </form>
  )
}

export default function Studio({ input, queue, connected, navigate }: StudioProps) {
  const [activeTab, setActiveTab] = useState<StudioTab>('chat')
  const [dialog, setDialog] = useState<'settings' | 'add' | null>(
    queue.jobs.length && input.error ? 'add' : null
  )
  const [geminiApiKey, setGeminiApiKey] = useState(() => sessionStorage.getItem('yt_gemini_api_key') || '')
  const close = () => setDialog(null)
  const recent = queue.recentVideos.filter(id => !queue.jobs.some(job => job.id === id))

  const addForm = (
    <>
      <VideoInput {...input} inStudio onSubmit={(value, force) => {
        const success = input.onSubmit(value, force)
        setDialog(success ? null : 'add')
        return success
      }} />
      {recent.length > 0 && (
        <RecentVideos ids={recent} onSelect={id => {
          queue.addVideos([id], false, true)
          close()
        }} />
      )}
    </>
  )

  const list = (
    <VideoList
      jobs={queue.jobs}
      activeId={queue.active?.id}
      onSelect={queue.selectVideo}
      onRemove={queue.removeVideo}
      onRetry={job => queue.addVideos([job.id], job.force)}
      onAdd={() => setDialog('add')}
    />
  )

  return (
    <>
      <Navbar navigate={navigate} openSettings={() => setDialog('settings')} />
      <main id="studio-workspace" className="max-w-[1280px] mx-auto px-4 sm:px-8 pt-3 sm:pt-6 pb-10">
        {!queue.jobs.length ? (
          <div className="mx-auto max-w-[720px] pt-[10vh]">
            <h2 className="font-display text-center text-[clamp(36px,5vw,60px)] tracking-tight leading-none mb-9">
              Add your first video
            </h2>
            {addForm}
          </div>
        ) : !queue.active ? (
          <div className="mx-auto max-w-2xl pt-[8vh]">{list}</div>
        ) : (
          <div className="flex flex-col gap-4 lg:grid lg:grid-cols-[minmax(0,1fr)_minmax(0,1.06fr)] lg:grid-rows-[auto_1fr] lg:gap-x-7 lg:gap-y-5">
            {list}
            {/* Background answers stay with their video. Only the active player is mounted. */}
            {queue.jobs.filter(job => job.status === 'ready').map(job => (
              <VideoWorkspace
                key={job.id}
                videoId={job.id}
                active={queue.active?.id === job.id}
                onTitle={title => queue.setTitle(job.id, title)}
                activeTab={activeTab}
                setActiveTab={setActiveTab}
                geminiApiKey={geminiApiKey}
                onAddVideos={links => {
                  if (!links || !input.onSubmit(links, false)) setDialog('add')
                }}
              />
            ))}
          </div>
        )}
      </main>

      {dialog === 'add' && queue.jobs.length > 0 && (
        <StudioDialog title="Add videos" onClose={close}>{addForm}</StudioDialog>
      )}
      {dialog === 'settings' && (
        <StudioDialog title="Studio settings" onClose={close}>
          <SettingsForm connected={connected} apiKey={geminiApiKey} save={key => {
            if (key) sessionStorage.setItem('yt_gemini_api_key', key)
            else sessionStorage.removeItem('yt_gemini_api_key')
            setGeminiApiKey(key)
            close()
          }} />
        </StudioDialog>
      )}
    </>
  )
}
