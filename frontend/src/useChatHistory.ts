import { useEffect, useState, useRef } from 'react'
import { readSessions, saveChat, type ChatSession } from './chatHistory'
import type { ChatMessage } from './types'
import { BACKEND_URL } from './videos'

import type { useVideoQueue } from './useVideoQueue'

export function useChatHistory(queue: ReturnType<typeof useVideoQueue>) {
  const [sessions, setSessions] = useState(() => readSessions(localStorage))
  const [selected, select] = useState(() => sessionStorage.getItem('yt_current_chat'))
  const [storageError, setStorageError] = useState('')
  const session = sessions.find(item => item.id === selected)
  const videoIds = queue.jobs.filter(job => job.status === 'ready').map(job => job.id)
  const excluded = queue.excluded.filter(id => videoIds.includes(id))
  const sources = videoIds.filter(id => !excluded.includes(id))
  useEffect(() => {
    sessionStorage.setItem('yt_current_chat', selected ?? '')
  }, [selected])

  // Keep the source list current even if a video finishes while an answer streams.
  useEffect(() => {
    if (!session || !videoIds.length || (session.videoIds.join() === videoIds.join()
      && session.excluded.join() === excluded.join())) return
    setSessions(prev => prev.map(item => item.id === selected ? { ...item, videoIds, excluded } : item))
  }, [session, selected, videoIds, excluded])

  const previous = useRef(sessions)
  useEffect(() => {
    try {
      for (const item of sessions) {
        const old = previous.current.find(other => other.id === item.id)
        if (old?.messages !== item.messages || old.videoIds !== item.videoIds || old.excluded !== item.excluded) {
          if (!saveChat(localStorage, item)) {
            setStorageError('Limited browser storage. This chat was saved without the retrieved chunks.')
          }
        }
      }
      previous.current = sessions
    } catch {
      setStorageError('Browser storage is full or unavailable. New messages may be lost on reload.')
    }
  }, [sessions])

  function remove(session: ChatSession) {
    if (session.streaming) return
    try {
      localStorage.removeItem(session.id)
      setSessions(prev => prev.filter(item => item.id !== session.id))
      if (selected === session.id) select(null)
    } catch {
      setStorageError('Could not delete this chat from browser storage.')
    }
  }

  async function send(promptText: string, headers: Record<string, string>, detailed: boolean) {
    if (!sources.length) return
    if (session?.streaming || !promptText.trim()) return
    const messages = session?.messages ?? []
    const id = session?.id ?? `yt_session_${crypto.getRandomValues(new Uint32Array(4)).join('-')}`
    const userMessage: ChatMessage = {
      sourceIds: queue.jobs.map(job => sources.includes(job.id) ? job.id : ''),
      id: `msg-${Date.now()}`,
      role: 'user',
      text: promptText,
      createdAt: Date.now(),
    }
    const conversation = [...messages, userMessage]
    select(id)
    setSessions(prev => [{ id, videoIds, excluded, messages: conversation, streaming: true },
      ...prev.filter(item => item.id !== id)])

    function finish(message: ChatMessage) {
      setSessions(prev => prev.map(item => item.id === id
        ? { ...item, streaming: false, tokens: undefined, status: null, messages: [...conversation, message] }
        : item))
    }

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
          detailed,
          video_ids: sources,
          video_numbers: sources.map(id => queue.jobs.findIndex(job => job.id === id) + 1),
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
      const diagnostics: Pick<ChatMessage, 'sources' | 'cached' | 'usage'> = {}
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
              if (detailed && eventData.type === 'sources') {
                if (eventData.cached) diagnostics.cached = true
                else diagnostics.sources = eventData.sources
              } else if (detailed && eventData.type === 'done') {
                if (eventData.cached) diagnostics.cached = true
                if (eventData.usage) diagnostics.usage = eventData.usage
              } else if (eventData.type === 'status') {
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
        ...diagnostics,
        sourceIds: userMessage.sourceIds,
        id: `asst-${Date.now()}`,
        role: 'model',
        text: accumulatedText || 'No response received from Gemini.',
        createdAt: Date.now(),
      }

      finish(assistantMessage)
    } catch (error) {
      const errorMessage: ChatMessage = {
        id: `err-${Date.now()}`,
        role: 'model',
        text: `**Request Failed:** ${error instanceof Error ? error.message : 'Unable to get an answer.'}`,
        createdAt: Date.now(),
      }
      finish(errorMessage)
    }
  }

  return { sessions, session, sources, select, send, remove, storageError }
}
