import assert from 'node:assert/strict'
import test from 'node:test'
import { formatTimestampsToLinks as format } from '../src/citations.ts'

test('each grouped citation becomes an independent seek link', () => {
  assert.equal(format('Re-ranking [Video 2 · 00:00, Video 2 · 37:13]'),
    'Re-ranking [Video 2 · 00:00](#t=0&v=2) [Video 2 · 37:13](#t=2233&v=2)')
  assert.equal(format('[Video 1 · 00:00, Video 1 · 21:41].'),
    '[Video 1 · 00:00](#t=0&v=1) [Video 1 · 21:41](#t=1301&v=1).')
})

test('preserves video numbers across abbreviated and mixed citations', () => {
  assert.equal(format('[Video 2, 01:02, 03:04; Video 1 · 1:02:03]'),
    '[Video 2 · 01:02](#t=62&v=2) [Video 2 · 03:04](#t=184&v=2) [Video 1 · 1:02:03](#t=3723&v=1)')
  assert.equal(format('[00:10, 02:05] [01:02](https://example.com)'),
    '[00:10](#t=10) [02:05](#t=125) [01:02](#t=62)')
})

test('leaves ordinary markdown, partial streams and malformed groups untouched', () => {
  for (const text of ['[read more](https://example.com)', '[Video 2 · 00:00, Video', '[00:00, notes]', '[00:00,]']) {
    assert.equal(format(text), text)
  }
})
