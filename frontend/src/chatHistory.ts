import type { ChatMessage } from './types'

export interface ChatSession {
  id: string
  videoId: string
  messages: ChatMessage[]
  streaming?: boolean
  tokens?: string
  status?: string | null
}

export function readSessions(storage: Storage): ChatSession[] {
  const sessions: ChatSession[] = []
  for (let i = 0; i < storage.length; i++) {
    const id = storage.key(i)
    // The original single chat for a video has no session suffix.
    const match = id?.match(/^yt_chat_([\w-]{11})(?::[\w-]+)?$/)
    if (!id || !match) continue
    try {
      const messages = JSON.parse(storage.getItem(id) || '[]')
      if (!Array.isArray(messages) || !messages.length) continue
      if (!messages.every(message => message && typeof message.text === 'string'
        && (message.role === 'user' || message.role === 'model'))) continue
      sessions.push({ id, videoId: match[1], messages })
    } catch {
      // Skip a damaged entry without hiding the other conversations.
    }
  }
  return sessions.sort((a, b) => lastActivity(b) - lastActivity(a))
}

export function lastActivity(session: ChatSession) {
  return session.messages.at(-1)?.createdAt || 0
}

export function chatTitle(session: ChatSession) {
  return session.messages.find(message => message.role === 'user')?.text || 'Untitled chat'
}

export function freshChatSelection(selected: Record<string, string | null>, ids: string[]) {
  // An explicit null starts an empty chat. Missing selections resume the latest chat.
  const next = { ...selected }
  for (const id of ids) next[id] = null
  return next
}

export function currentChat(sessions: ChatSession[], videoId: string, selected?: string | null) {
  if (selected === null) return undefined
  return sessions.find(session => session.videoId === videoId && session.id === selected)
    ?? sessions.find(session => session.videoId === videoId)
}

export function saveChat(storage: Storage, session: ChatSession) {
  storage.setItem(session.id, JSON.stringify(session.messages))
}
