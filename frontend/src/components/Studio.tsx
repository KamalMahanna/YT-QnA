import { useState } from 'react'
import { StudioDialog } from './StudioDialog'
import type { useChatHistory } from '../useChatHistory'
import { Eye, EyeOff } from 'lucide-react'
import { Navbar } from './Navbar'
import { StickerButton } from './StickerPrimitives'
import { VideoInput, type VideoInputProps } from './VideoInput'
import { RecentVideos, VideoList } from './VideoList'
import { VideoWorkspace } from './VideoWorkspace'
import type { Navigate } from '../navigation'
import type { useVideoQueue } from '../useVideoQueue'

interface StudioProps {
  chats: ReturnType<typeof useChatHistory>
  openHistory: () => void
  input: VideoInputProps
  queue: ReturnType<typeof useVideoQueue>
  connected: boolean
  navigate: Navigate
}

function SettingsForm({ apiKey, detailed, save, connected }: {
  apiKey: string
  detailed: boolean
  save: (key: string, enabled: boolean) => void
  connected: boolean
}) {
  const [enabled, setEnabled] = useState(detailed)
  const [draft, setDraft] = useState(apiKey)
  const [show, setShow] = useState(false)

  return (
    <form className="space-y-4 text-base" onSubmit={event => {
      event.preventDefault()
      save(draft.trim(), enabled)
    }}>
      <div className="border-b-2 border-ink/20 pb-4">
        <div className="flex items-center justify-between gap-3 mb-1">
          <label htmlFor="detailed-mode" className="font-extrabold cursor-pointer">Detailed mode</label>
          <button type="button" role="switch" id="detailed-mode" aria-checked={enabled}
            onClick={() => setEnabled(!enabled)}
            className="w-12 p-1 rounded-full border-2 border-ink aria-checked:bg-sesame cursor-pointer">
            <span className={`block size-4 bg-ink rounded-full transition-transform ${enabled ? 'translate-x-5' : ''}`} />
          </button>
        </div>
        <p className="text-sm">Show video chunk counts and save retrieved chunks and token usage with new answers on this browser.</p>
      </div>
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
        {apiKey && <button type="button" onClick={() => save('', enabled)} className="cursor-pointer underline font-bold">Use server key</button>}
        <StickerButton type="submit" variant="secondary" size="sm">Save settings</StickerButton>
      </div>
      <p className="border-t-2 border-ink/20 pt-4 text-sm">Server {connected ? 'connected' : 'connecting…'}</p>
    </form>
  )
}

export default function Studio({
  input, queue, connected, navigate, chats, openHistory,
}: StudioProps) {
  const [dialog, setDialog] = useState<'settings' | 'add' | null>(
    queue.jobs.length && input.error ? 'add' : null
  )
  const [detailed, setDetailed] = useState(() => localStorage.getItem('yt_detailed_mode') === 'true')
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
      {queue.jobs.length > 0 && recent.length > 0 && (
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
      excluded={queue.excluded}
      onToggle={queue.toggleSource}
      activeId={queue.active?.id}
      onSelect={queue.selectVideo}
      onRemove={queue.removeVideo}
      onRetry={job => queue.addVideos([job.id], job.force)}
      onAdd={() => setDialog('add')}
    />
  )

  return (
    <>
      <Navbar
        navigate={navigate}
        openHistory={openHistory}
        openSettings={() => setDialog('settings')}
        onNewChat={queue.active ? () => {
          chats.select(null)
          queue.startAnalysis([], false)
          input.onChange('')
        } : undefined}
      />
      <main id="studio-workspace" className="max-w-[1280px] mx-auto px-4 sm:px-8 pt-3 sm:pt-6 pb-10">
        {chats.storageError && <p role="alert" className="mb-3 font-bold text-base">{chats.storageError}</p>}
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
            <VideoWorkspace
              detailed={detailed}
              queue={queue}
              videoId={queue.active.id}
              chats={chats}
              geminiApiKey={geminiApiKey}
              onAddVideos={links => {
                if (!links || !input.onSubmit(links, false)) setDialog('add')
              }}
            />
          </div>
        )}
      </main>

      {dialog === 'add' && queue.jobs.length > 0 && (
        <StudioDialog title="Add videos" onClose={close}>{addForm}</StudioDialog>
      )}
      {dialog === 'settings' && (
        <StudioDialog title="Studio settings" onClose={close}>
          <SettingsForm connected={connected} apiKey={geminiApiKey} detailed={detailed} save={(key, enabled) => {
            setDetailed(enabled)
            localStorage.setItem('yt_detailed_mode', String(enabled))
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
