import type { ChatMessage } from './types'

export interface ChatSession {
  id: string
  videoIds: string[]
  excluded: string[]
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
    if (!id || (!match && !/^yt_session_[\w-]+$/.test(id))) continue
    try {
      const data = JSON.parse(storage.getItem(id) || 'null')
      const { messages, videoIds, excluded } = Array.isArray(data) && match
        ? { messages: data, videoIds: [match[1]], excluded: [] } : data
      if (!Array.isArray(videoIds) || !videoIds.length || !videoIds.every(id => /^[\w-]{11}$/.test(id))) continue
      if (!Array.isArray(excluded)) continue
      if (!Array.isArray(messages) || !messages.length) continue
      if (!messages.every(message => message && typeof message.text === 'string'
        && (message.role === 'user' || message.role === 'model'))) continue
      sessions.push({ id, videoIds, excluded, messages })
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

export function saveChat(storage: Storage, { id, videoIds, excluded, messages }: ChatSession) {
  try {
    storage.setItem(id, JSON.stringify({ videoIds, excluded, messages }))
    return true
  } catch (error) {
    // Keep the conversation if the full retrieved text exceeds browser storage.
    if (!messages.some(message => message.sources?.length)) throw error
    const compact = messages.map(message => ({ ...message, sources: undefined }))
    storage.setItem(id, JSON.stringify({ videoIds, excluded, messages: compact }))
    return false
  }
}
