import test from 'node:test'
import assert from 'node:assert/strict'
import { chatTitle, readSessions, saveChat } from '../src/chatHistory.ts'

const first = 'zjkBMFhNj_g'
const second = 'HeQX2HjkcNo'
const message = (text, createdAt) => ({ role: 'user', text, createdAt, id: String(createdAt) })

function storage() {
  const entries = new Map()
  return {
    get length() { return entries.size },
    key: i => [...entries.keys()][i],
    getItem: key => entries.get(key) ?? null,
    setItem: (key, value) => entries.set(key, value),
    removeItem: key => entries.delete(key),
  }
}

test('legacy video chats remain available even outside recent videos', () => {
  const store = storage()
  store.setItem('yt_recent_videos', JSON.stringify([second]))
  store.setItem('yt_chat_' + first, JSON.stringify([message('Original question', 1)]))
  store.setItem('yt_chat_' + second, 'bad JSON')
  store.setItem('yt_summary_' + first, 'a summary')
  const chats = readSessions(store)
  assert.equal(chats.length, 1)
  assert.deepEqual(chats[0].videoIds, [first])
  assert.equal(chatTitle(chats[0]), 'Original question')
})

test('chats are newest first and retain distinct sources', () => {
  const store = storage()
  const session = (videoId, id, time) => ({
    id: `yt_chat_${videoId}:${id}`, videoIds: [videoId], excluded: [], messages: [message(id, time)],
  })
  const a = session(first, 'intro', 1)
  const b = session(first, 'examples', 3)
  const c = session(second, 'keypoints', 2)
  for (const chat of [a, b, c]) saveChat(store, chat)
  const chats = readSessions(store)
  assert.deepEqual(chats, [b, c, a])
  a.messages.push(message('Follow-up', 4))
  saveChat(store, a)
  assert.deepEqual(readSessions(store), [a, b, c])
  store.removeItem(a.id)
  assert.deepEqual(readSessions(store), [b, c])
})

test('saving a conversation does not persist transient stream state', () => {
  const store = storage()
  const chat = { id: 'yt_chat_' + first, videoIds: [first], excluded: [], messages: [message('Why?', 1)] }
  saveChat(store, { ...chat, streaming: true, tokens: 'partial answer' })
  assert.deepEqual(readSessions(store), [chat])
})

test('a session preserves source choices and citation targets independently of playback', () => {
  const store = storage()
  const chat = {
    id: 'yt_session_123', videoIds: [first, second], excluded: [first],
    messages: [{ ...message('Compare', 1), sourceIds: [first, second] }],
  }
  saveChat(store, chat)
  assert.deepEqual(readSessions(store), [chat])
  saveChat(store, { ...chat, videoIds: [second], excluded: [] })
  const [saved] = readSessions(store)
  assert.deepEqual(saved.videoIds, [second])
  assert.deepEqual(saved.messages[0].sourceIds, [first, second])
})

test('detailed answers retain usage even when chunks exceed storage capacity', () => {
  const store = storage()
  const answer = {
    ...message('Answer', 2), role: 'model', usage: { prompt_token_count: 730 },
    sources: [{ video_id: first, timestamp: '03:15', text: 'Full excerpt' }],
  }
  const chat = { id: 'yt_session_test', videoIds: [first], excluded: [], messages: [answer] }
  assert.equal(saveChat(store, chat), true)
  assert.deepEqual(readSessions(store), [chat])
  const save = store.setItem
  store.setItem = (key, value) => {
    if (value.includes('Full excerpt')) throw new Error('Storage full')
    save(key, value)
  }
  assert.equal(saveChat(store, chat), false)
  const [restored] = readSessions(store)
  assert.equal(restored.messages[0].text, 'Answer')
  assert.equal(restored.messages[0].sources, undefined)
  assert.deepEqual(restored.messages[0].usage, answer.usage)
})
