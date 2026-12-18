import { useEffect, useState } from 'react'
import { currentChat, freshChatSelection, readSessions, saveChat, type ChatSession } from './chatHistory'
import type { ChatMessage } from './types'
import { BACKEND_URL } from './videos'

export function useChatHistory() {
  const [sessions, setSessions] = useState(() => readSessions(localStorage))
  const [selected, setSelected] = useState<Record<string, string | null>>(() => {
    try {
      return JSON.parse(sessionStorage.getItem('yt_selected_chats') || '{}') ?? {}
    } catch {
      return {}
    }
  })
  useEffect(() => {
    sessionStorage.setItem('yt_selected_chats', JSON.stringify(selected))
  }, [selected])
  const [storageError, setStorageError] = useState('')

  function activeFor(videoId: string) {
    return currentChat(sessions, videoId, selected[videoId])
  }

  function select(videoId: string, id: string | null) {
    setSelected(prev => ({ ...prev, [videoId]: id }))
  }

  function startNew(ids: string[]) {
    setSelected(prev => freshChatSelection(prev, ids))
  }

  function remove(session: ChatSession) {
    if (session.streaming) return
    try {
      localStorage.removeItem(session.id)
      setSessions(prev => prev.filter(item => item.id !== session.id))
      if (activeFor(session.videoId)?.id === session.id) select(session.videoId, null)
    } catch {
      setStorageError('Could not delete this chat from browser storage.')
    }
  }

  function save(session: ChatSession) {
    setSessions(prev => [session, ...prev.filter(item => item.id !== session.id)])
    try {
      saveChat(localStorage, session)
    } catch {
      setStorageError('Browser storage is unavailable or full. New messages may be lost when you reload.')
    }
  }

  async function send(videoId: string, promptText: string, headers: Record<string, string>) {
    const session = activeFor(videoId)
    if (session?.streaming || !promptText.trim()) return
    const messages = session?.messages ?? []
    const id = session?.id ?? `yt_chat_${videoId}:${crypto.getRandomValues(new Uint32Array(4)).join('-')}`
    const userMessage: ChatMessage = {
      id: `msg-${Date.now()}`,
      role: 'user',
      text: promptText,
      createdAt: Date.now(),
    }
    const conversation = [...messages, userMessage]
    select(videoId, id)
    save({ id, videoId, messages: conversation, streaming: true })

    // Always write to the originating conversation, even if the user switches chats.
    function updateStream(partial: Pick<ChatSession, 'tokens' | 'status'>) {
      setSessions(prev => prev.map(item => item.id === id ? { ...item, ...partial } : item))
    }

    try {
      const historyContext = messages.map((m) => ({
        role: m.role,
        text: m.text,
      }))

      const response = await fetch(`${BACKEND_URL}/api/chat/stream`, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          video_id: videoId,
          prompt: promptText,
          history: historyContext,
        }),
      })

      if (!response.ok) {
        let detail = `Request failed (${response.status})`
        try {
          const errData = await response.json()
          detail = errData.detail || errData.error || detail
        } catch {
          // ignore non-JSON body
        }
        throw new Error(detail)
      }

      if (!response.body) {
        throw new Error('ReadableStream not supported by browser.')
      }

      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let pending = ''
      let accumulatedText = ''
      let streamError: string | null = null

      while (true) {
        const { value, done } = await reader.read()
        if (done) break

        pending += decoder.decode(value, { stream: true })
        const lines = pending.split('\n')
        pending = lines.pop() ?? ''

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            try {
              const eventData = JSON.parse(line.slice(6))
              if (eventData.type === 'status') {
                updateStream({ status: eventData.message || 'Retrying request...' })
              } else if (eventData.type === 'token') {
                accumulatedText += eventData.token
                updateStream({ tokens: accumulatedText, status: null })
              } else if (eventData.type === 'error') {
                streamError = eventData.error || 'Failed to generate response.'
              }
            } catch {
              // Ignore malformed events
            }
          }
        }
      }

      if (streamError) {
        throw new Error(streamError)
      }

      const assistantMessage: ChatMessage = {
        id: `asst-${Date.now()}`,
        role: 'model',
        text: accumulatedText || 'No response received from Gemini.',
        createdAt: Date.now(),
      }

      save({ id, videoId, messages: [...conversation, assistantMessage] })
    } catch (error) {
      const errorMessage: ChatMessage = {
        id: `err-${Date.now()}`,
        role: 'model',
        text: `**Request Failed:** ${error instanceof Error ? error.message : 'Unable to get an answer.'}`,
        createdAt: Date.now(),
      }
      save({ id, videoId, messages: [...conversation, errorMessage] })
    }
  }

  return { sessions, activeFor, select, startNew, send, remove, storageError }
}
