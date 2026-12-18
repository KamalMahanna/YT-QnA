import { useState } from 'react'
import { History, Search, Trash2 } from 'lucide-react'
import { chatTitle, lastActivity, type ChatSession } from '../chatHistory'
import { videoTitle } from '../videos'
import { StudioDialog } from './StudioDialog'

interface ChatHistoryProps {
  sessions: ChatSession[]
  onClose: () => void
  onResume: (session: ChatSession) => void
  onRemove: (session: ChatSession) => void
}

const dateFormat = new Intl.DateTimeFormat(undefined, {
  month: 'short', day: 'numeric', year: 'numeric', hour: 'numeric', minute: '2-digit',
})

export function ChatHistory({ sessions, onClose, onResume, onRemove }: ChatHistoryProps) {
  const [search, setSearch] = useState('')
  const [confirmId, setConfirmId] = useState<string | null>(null)
  const query = search.trim().toLowerCase()
  const matches = sessions.filter(session => !query ||
    session.videoId.toLowerCase().includes(query) ||
    videoTitle(session.videoId)?.toLowerCase().includes(query) ||
    session.messages.some(message => message.text.toLowerCase().includes(query))
  )

  return (
    <StudioDialog title="Chat history" onClose={onClose}>
      {sessions.length === 0 ? (
        <div className="text-center py-8">
          <History className="mx-auto mb-4" size={36} aria-hidden="true" />
          <p className="font-bold">No saved chats yet</p>
          <p className="text-base mt-2">Ask a question about a video to start your first chat.</p>
        </div>
      ) : (
        <>
          <label className="flex items-center gap-2 rounded-xl border-[3px] border-ink px-3 focus-within:ring-4 ring-sesame">
            <Search size={18} aria-hidden="true" />
            <input
              type="search"
              aria-label="Search chat history"
              placeholder="Search messages and videos"
              className="w-full min-w-0 py-2.5 text-base focus-visible:outline-none! focus-visible:shadow-none!"
              value={search}
              onChange={event => {
                setSearch(event.target.value)
                setConfirmId(null)
              }}
            />
          </label>
          <ul className="mt-4 max-h-[50dvh] overflow-y-auto divide-y-2 divide-ink/15">
            {matches.map(session => {
              const title = chatTitle(session)
              return (
                <li key={session.id} className="flex gap-2 items-center py-2">
                  {confirmId === session.id ? (
                    <div className="w-full p-3 bg-sesame rounded-xl text-base">
                      <p className="font-extrabold">Delete this chat?</p>
                      <p className="truncate">{title}</p>
                      <div className="flex justify-end gap-5 mt-3 font-bold">
                        <button className="cursor-pointer hover:underline" onClick={() => setConfirmId(null)}>Cancel</button>
                        <button className="cursor-pointer bg-ink text-cream rounded-lg px-4 py-2" onClick={() => {
                          onRemove(session)
                          setConfirmId(null)
                        }}>Delete</button>
                      </div>
                    </div>
                  ) : (
                    <>
                      <button
                        onClick={() => onResume(session)}
                        className="min-w-0 flex-1 text-left cursor-pointer hover:bg-sesame rounded-xl p-2"
                        title={title}
                      >
                        <span className="block font-extrabold text-base truncate">{title}</span>
                        <span className="block truncate text-sm font-semibold">
                          {videoTitle(session.videoId) || `youtu.be/${session.videoId}`}
                        </span>
                        <span className="block text-xs text-muted">
                          {session.streaming ? 'Answering…' : lastActivity(session) ? dateFormat.format(lastActivity(session)) : 'Saved chat'}
                        </span>
                      </button>
                      <button
                        aria-label={`Delete chat “${title}”`}
                        disabled={session.streaming}
                        title="Delete chat"
                        className="rounded-xl p-3 hover:bg-sesame cursor-pointer disabled:opacity-40"
                        onClick={() => setConfirmId(session.id)}
                      >
                        <Trash2 size={17} aria-hidden="true" />
                      </button>
                    </>
                  )}
                </li>
              )
            })}
          </ul>
          {matches.length === 0 && <p role="status" className="text-base text-center py-5">No matching chats.</p>}
          <p className="mt-4 text-sm text-muted">Chats are saved on this browser.</p>
        </>
      )}
    </StudioDialog>
  )
}
