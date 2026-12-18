import test from 'node:test'
import assert from 'node:assert/strict'
import { chatTitle, currentChat, freshChatSelection, readSessions, saveChat } from '../src/chatHistory.ts'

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
  assert.equal(chats[0].videoId, first)
  assert.equal(chatTitle(chats[0]), 'Original question')
})

test('chats are newest first and each selection is scoped to one video', () => {
  const store = storage()
  const session = (videoId, id, time) => ({
    id: `yt_chat_${videoId}:${id}`, videoId, messages: [message(id, time)],
  })
  const a = session(first, 'intro', 1)
  const b = session(first, 'examples', 3)
  const c = session(second, 'keypoints', 2)
  for (const chat of [a, b, c]) saveChat(store, chat)
  const chats = readSessions(store)
  assert.deepEqual(chats, [b, c, a])
  assert.deepEqual(currentChat(chats, first), b)
  assert.deepEqual(currentChat(chats, first, a.id), a)
  assert.deepEqual(currentChat(chats, second, a.id), c)
  assert.equal(currentChat(chats, first, null), undefined)

  a.messages.push(message('Follow-up', 4))
  saveChat(store, a)
  assert.deepEqual(readSessions(store), [a, b, c])
  store.removeItem(a.id)
  assert.deepEqual(readSessions(store), [b, c])
})

test('saving a conversation does not persist transient stream state', () => {
  const store = storage()
  const chat = { id: 'yt_chat_' + first, videoId: first, messages: [message('Why?', 1)] }
  saveChat(store, { ...chat, streaming: true, tokens: 'partial answer' })
  assert.deepEqual(readSessions(store), [chat])
})

test('fresh analysis ignores selected and implicit chats without losing history', () => {
  const store = storage()
  const sessions = [first, second].map((videoId, index) => ({
    id: `yt_chat_${videoId}`, videoId, messages: [message('Old question', 2 - index)],
  }))
  for (const session of sessions) saveChat(store, session)
  const previous = { [first]: sessions[0].id, other: 'keep' }
  const selected = freshChatSelection(previous, [first, second])

  for (const id of [first, second]) {
    assert.equal(currentChat(sessions, id, selected[id]), undefined)
  }
  assert.equal(selected.other, 'keep')
  assert.deepEqual(readSessions(store), sessions)
  assert.equal(currentChat(sessions, first, previous[first]), sessions[0])
})
