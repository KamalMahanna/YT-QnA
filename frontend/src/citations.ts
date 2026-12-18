export function formatTimestampsToLinks(text: string): string {
  return text.replace(/\[([^[\]]+)\](?:\([^)]*\))?/g, (original, group: string) => {
    // Read a whole citation before treating a comma as a list separator.
    // "Video 2, 00:00" is also a valid single citation.
    const entry = /\s*(?:Video\s+(\d+)\s*[·,:-]\s*)?(\d{1,2}:\d{2}(?::\d{2})?)\s*(?:[,;](?=\s*\S)|$)/iy
    const links: string[] = []
    let video: string | undefined
    while (entry.lastIndex < group.length) {
      const match = entry.exec(group)
      if (!match) return original
      // In [Video 2 · 00:00, 37:13] both times refer to video 2.
      video = match[1] ?? video
      const timestamp = match[2]
      const seconds = timestamp.split(':').reduce((total, part) => total * 60 + Number(part), 0)
      links.push(video
        ? `[Video ${video} · ${timestamp}](#t=${seconds}&v=${video})`
        : `[${timestamp}](#t=${seconds})`)
    }
    return links.join(' ')
  })
}
