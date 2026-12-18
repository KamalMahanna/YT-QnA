import { useEffect, useRef, useState } from 'react'
import { enqueue, parseVideos, processVideo, type VideoJob } from './videos'

function storedIds(storage: Storage, key: string): string[] {
  try {
    const ids: unknown = JSON.parse(storage.getItem(key) || '[]')
    return Array.isArray(ids) ? parseVideos(ids.join(' ')).ids : []
  } catch {
    return []
  }
}

export function useVideoQueue() {
  const [jobs, setJobs] = useState<VideoJob[]>(() =>
    storedIds(sessionStorage, 'yt_studio_videos').map(id => ({ id, status: 'ready' }))
  )
  const [selected, setSelected] = useState<string | null>(() => sessionStorage.getItem('yt_studio_active'))
  const [historyVideo, setHistoryVideo] = useState<string | null>(null)
  const [recentVideos, setRecentVideos] = useState(() => storedIds(localStorage, 'yt_recent_videos'))
  const running = useRef(new Map<string, AbortController>())

  // Keep the requested chat visible even if re-indexing is still running or failed.
  const active = jobs.find(job => job.id === selected && (job.status === 'ready' || job.id === historyVideo))
    ?? jobs.find(job => job.status === 'ready')

  useEffect(() => {
    const ready = jobs.filter(job => job.status === 'ready').map(job => job.id)
    sessionStorage.setItem('yt_studio_videos', JSON.stringify(ready))
    sessionStorage.setItem('yt_studio_active', active?.id ?? '')
  }, [jobs, active])

  useEffect(() => {
    localStorage.setItem('yt_recent_videos', JSON.stringify(recentVideos))
  }, [recentVideos])

  useEffect(() => {
    const controllers = running.current
    return () => {
      for (const controller of controllers.values()) controller.abort()
      controllers.clear()
    }
  }, [])

  // Limit simultaneous ingestions. Each slot stays occupied until polling finishes.
  useEffect(() => {
    for (const job of jobs) {
      if (running.current.size >= 2) break
      if (job.status !== 'queued' || running.current.has(job.id)) continue
      const { id } = job
      const controller = new AbortController()
      running.current.set(id, controller)
      const update = (next: VideoJob) => setJobs(prev => prev.map(item => item.id === id ? next : item))
      update({ ...job, status: 'processing' })
      processVideo(job, controller.signal)
        .then(result => {
          if (controller.signal.aborted) return
          if (job.force) localStorage.removeItem(`yt_summary_${id}`)
          setSelected(prev => prev || id)
          setRecentVideos(prev => [id, ...prev.filter(other => other !== id)].slice(0, 8))
          update(result)
        })
        .catch(error => {
          if (!controller.signal.aborted) {
            update({ ...job, status: 'failed', error: error.message || 'Could not process video.' })
          }
        })
        .finally(() => {
          if (!controller.signal.aborted) running.current.delete(id)
        })
    }
  }, [jobs])

  function startAnalysis(ids: string[], force: boolean) {
    // Home starts a separate batch. Discard late results from the previous one.
    for (const controller of running.current.values()) controller.abort()
    running.current.clear()
    setHistoryVideo(null)
    setSelected(null)
    setJobs(enqueue([], ids, force))
  }

  function addVideos(ids: string[], force = false, selectFirst = false) {
    setJobs(prev => enqueue(prev, ids, force))
    if (active && (selectFirst || ids.every(id => jobs.some(job => job.id === id && job.status === 'ready')))) {
      setSelected(ids[0])
    }
  }

  function removeVideo(id: string) {
    if (historyVideo === id) setHistoryVideo(null)
    running.current.get(id)?.abort()
    running.current.delete(id)
    setJobs(prev => prev.filter(job => job.id !== id))
    if (id === selected) setSelected(jobs.find(job => job.id !== id && job.status === 'ready')?.id ?? null)
  }

  function restoreVideo(id: string) {
    // A saved chat can be read immediately, just like a video restored on reload.
    setJobs(prev => prev.some(job => job.id === id)
      ? prev
      : [...prev, { id, status: 'ready' }])
    setSelected(id)
    setHistoryVideo(id)
  }

  function setTitle(id: string, title: string) {
    localStorage.setItem(`yt_title_${id}`, title)
    setJobs(prev => prev.map(job => job.id === id ? { ...job, title } : job))
  }

  return { jobs, active, recentVideos, startAnalysis, addVideos, removeVideo, restoreVideo, setTitle, selectVideo: setSelected }
}
