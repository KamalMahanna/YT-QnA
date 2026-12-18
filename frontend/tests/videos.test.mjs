import assert from 'node:assert/strict'
import test from 'node:test'
import { enqueue, fetchSummary, parseVideos, processVideo, videoRequest } from '../src/videos.ts'

const first = 'zjkBMFhNj_g'
const second = 'HeQX2HjkcNo'
const watch = `https://www.youtube.com/watch?v=${first}`
const short = `https://youtu.be/${second}`

test('summary requests use the video cache unless explicitly regenerated', async t => {
  const { signal } = new AbortController()
  const headers = { 'X-Gemini-Api-Key': 'test' }
  const calls = []
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, '/api/video/summary')
    assert.equal(options.method, 'POST')
    assert.equal(options.signal, signal)
    assert.equal(options.headers, headers)
    const body = JSON.parse(options.body)
    calls.push(body)
    return Response.json({ video_id: first, summary: body.force ? 'New' : 'Cached' })
  })
  assert.equal(await fetchSummary(first, false, headers, signal), 'Cached')
  assert.equal(await fetchSummary(first, true, headers, signal), 'New')
  assert.deepEqual(calls, [{ video_id: first, force: false }, { video_id: first, force: true }])
})

test('failed, empty and mismatched summaries cannot be saved as valid results', async t => {
  const responses = [
    Response.json({ detail: 'Unavailable' }, { status: 503 }),
    Response.json({ summary: '   ' }),
    Response.json({ video_id: second, summary: 'Unrelated' }),
  ]
  t.mock.method(globalThis, 'fetch', async () => responses.shift())
  const load = () => fetchSummary(first, false, {}, new AbortController().signal)
  await assert.rejects(load, /Unavailable/)
  await assert.rejects(load, /Could not load the summary/)
  await assert.rejects(load, /Unexpected video ID/)
})

test('different links to the same video produce one job in input order', () => {
  const input = `${watch}&t=9, ${short}?si=abc
    youtube.com/shorts/${first} https://m.youtube.com/embed/${second}
    https://www.youtube.com/live/${first} ${second}`
  assert.deepEqual(parseVideos(input), { ids: [first, second], invalid: [] })
})

test('invalid entries do not block valid videos', () => {
  const invalid = ['bad', 'https://example.com/watch?v=' + first, watch + 'xyz']
  assert.deepEqual(parseVideos([short, ...invalid].join(' ')), { ids: [second], invalid })
})

test('adding a batch keeps existing jobs, retries failures and deduplicates', () => {
  const ready = { id: first, status: 'ready' }
  const failed = { id: second, status: 'failed', error: 'unavailable' }
  const jobs = enqueue([ready, failed], [first, second, second], false)
  assert.deepEqual(jobs, [ready, { id: second, status: 'queued', force: false }])
  const running = { id: second, status: 'processing' }
  assert.deepEqual(enqueue([ready, running], [first, second], true), [
    { id: first, status: 'queued', force: true }, running,
  ])
})

test('chat accepts links and add requests without intercepting ordinary questions', () => {
  assert.equal(videoRequest(`${watch} ${short}`), `${watch} ${short}`)
  assert.equal(videoRequest(`Please add these videos: ${watch}, ${short}.`), `${watch}\n${short}`)
  assert.equal(videoRequest('Can I add another YouTube video?'), '')
  assert.equal(videoRequest('Add more details about this video'), null)
  assert.equal(videoRequest(`Why does the speaker mention ${watch}?`), null)
})

test('a 202 polls only the corresponding video until it is ready', async t => {
  const controller = new AbortController()
  const fetch = t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(options.signal, controller.signal)
    if (url.endsWith('/process')) {
      assert.deepEqual(JSON.parse(options.body), { url: watch, force: true })
      return Response.json({ video_id: first, status: 'processing' }, { status: 202 })
    }
    assert.equal(url, '/api/video/status/' + first)
    return Response.json({ video_id: first, status: 'ready', chunk_count: 4 })
  })
  const result = await processVideo({ id: first, force: true }, controller.signal)
  assert.deepEqual(result, { id: first, status: 'ready', chunk_count: 4 })
  assert.equal(fetch.mock.callCount(), 2)
})

test('one failed video leaves the other result intact', async t => {
  t.mock.method(globalThis, 'fetch', async (_, options) => {
    if (JSON.parse(options.body).url === watch) return Response.json({ status: 'ready', video_id: first })
    return Response.json({ status: 'failed', error: 'Captions unavailable' }, { status: 500 })
  })
  const [ok, failed] = await Promise.allSettled([first, second].map(id =>
    processVideo({ id }, new AbortController().signal)
  ))
  assert.equal(ok.value.id, first)
  assert.equal(failed.reason.message, 'Captions unavailable')
})

test('blocked imports show a user-facing error instead of downloader instructions', async t => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({
    status: 'failed',
    error: `${first} This request was detected as a bot. Use use_po_token=True or switch to WEB client.`,
  }, { status: 500 }))
  await assert.rejects(processVideo({ id: first }, new AbortController().signal), {
    message: 'YouTube blocked access to this video. Try again later or use a different link.',
  })
})
