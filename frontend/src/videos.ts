import type { VideoStatus } from './types'

export const BACKEND_URL = import.meta.env?.VITE_BACKEND_URL || ''

export type VideoJob = {
  id: string
  title?: string
  status: 'queued' | 'processing' | 'ready' | 'failed'
  force?: boolean
  error?: string
  chunk_count?: number
}

const idPattern = /^[\w-]{11}$/

function videoId(value: string): string | null {
  if (idPattern.test(value)) return value
  try {
    const url = new URL(/^https?:\/\//i.test(value) ? value : `https://${value}`)
    const host = url.hostname.replace(/^www\./, '')
    const [, path, segment] = url.pathname.split('/')
    let id: string | null = null
    if (host === 'youtu.be') {
      id = path
    } else if (/^(?:[\w-]+\.)*youtube(?:-nocookie)?\.com$/.test(host)) {
      if (path === 'watch') id = url.searchParams.get('v')
      if (['shorts', 'embed', 'v', 'live'].includes(path)) id = segment
    }
    return id && idPattern.test(id) ? id : null
  } catch {
    return null
  }
}

export function parseVideos(input: string) {
  const ids = new Set<string>()
  const invalid: string[] = []
  for (const value of input.split(/[\s,;]+/).filter(Boolean)) {
    const id = videoId(value)
    if (id) ids.add(id)
    else invalid.push(value)
  }
  return { ids: [...ids], invalid }
}

export function enqueue(jobs: VideoJob[], ids: string[], force: boolean) {
  const next = [...jobs]
  for (const id of ids) {
    const index = next.findIndex(job => job.id === id)
    const job: VideoJob = { id, status: 'queued', force }
    if (index === -1) next.push(job)
    else if (next[index].status === 'failed' || (force && next[index].status === 'ready')) {
      next[index] = job
    }
  }
  return next
}

async function readStatus(response: Response, id: string): Promise<VideoStatus> {
  const data = await response.json().catch(() => null)
  if (!response.ok || !data || data.status === 'failed') {
    const detail = data?.detail || data?.error || `Video request failed (${response.status}).`
    if (/detected as a bot|confirm you['’]re not a bot/i.test(detail)) {
      throw new Error('YouTube blocked access to this video. Try again later or use a different link.')
    }
    throw new Error(detail)
  }
  if (data.video_id && data.video_id !== id) throw new Error('Unexpected video ID.')
  if (data.status !== 'processing' && data.status !== 'ready') {
    throw new Error('Indexing stopped. Please retry.')
  }
  return data
}

export async function processVideo(job: VideoJob, signal: AbortSignal): Promise<VideoJob> {
  const { id, force } = job
  const response = await fetch(`${BACKEND_URL}/api/video/process`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ url: `https://www.youtube.com/watch?v=${id}`, force }),
    signal,
  })
  let data = await readStatus(response, id)
  if (response.status === 202 || data.status === 'processing') {
    do {
      await new Promise(resolve => setTimeout(resolve, 2000))
      signal.throwIfAborted()
      const status = await fetch(`${BACKEND_URL}/api/video/status/${id}`, { signal })
      data = await readStatus(status, id)
    } while (data.status === 'processing')
  }
  return { id, status: 'ready', chunk_count: data.chunk_count }
}

// Plain links and explicit add requests go to the queue. Questions mentioning a URL stay in chat.
export function videoRequest(text: string): string | null {
  const command = /^(?:(?:can|could) (?:i|you) |i (?:want|would like) to )?(?:please )?(?:add|import|process)\b/i
  const links = text.match(/(?:https?:\/\/)?(?:[\w-]+\.)*(?:youtube(?:-nocookie)?\.com|youtu\.be)\/[^\s,;]+/gi)
  if (command.test(text)) {
    if (links) return links.map(link => link.replace(/[.!?)]+$/, '')).join('\n')
    const subject = text.replace(command, '').trim()
    if (/^(?:(?:another|more|new|next|second|multiple|a|some) )?(?:(?:yt|youtube) )?videos?(?: links?)?[?.!]?$/i.test(subject)) {
      return ''
    }
  }
  if (links && parseVideos(text).invalid.length === 0) return text
  return null
}

export const samples = [
  { id: 'zjkBMFhNj_g', title: 'Karpathy · Intro to LLMs' },
  { id: 'HeQX2HjkcNo', title: 'Veritasium · Math Paradox' },
  { id: 'MnrJzXM7U6o', title: 'Jobs · iPhone Keynote 2007' },
]

export function videoTitle(id: string) {
  return localStorage.getItem(`yt_title_${id}`) || samples.find(sample => sample.id === id)?.title
}

export async function fetchSummary(
  videoId: string, force: boolean, headers: Record<string, string>, signal: AbortSignal,
): Promise<string> {
  const response = await fetch(`${BACKEND_URL}/api/video/summary`, {
    method: 'POST',
    signal,
    headers,
    body: JSON.stringify({ video_id: videoId, force }),
  })
  const data = await response.json().catch(() => null)
  if (!response.ok || typeof data?.summary !== 'string' || !data.summary.trim()) {
    throw new Error(data?.detail || data?.error || 'Could not load the summary.')
  }
  if (data.video_id && data.video_id !== videoId) throw new Error('Unexpected video ID.')
  return data.summary.trim()
}
