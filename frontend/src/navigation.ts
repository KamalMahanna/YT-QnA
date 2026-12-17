import { useEffect, useLayoutEffect, useState } from 'react'

export type Destination = '/' | '/#storyline' | '/#architecture' | '/studio'
export type Navigate = (destination: Destination) => void

function currentPage() {
  return window.location.pathname + window.location.hash
}

function scrollToDestination() {
  const section = document.getElementById(window.location.hash.slice(1))
  if (section instanceof HTMLDetailsElement) section.open = true
  if (section) section.scrollIntoView()
  else window.scrollTo({ top: 0, behavior: 'instant' })
}

export function useNavigation() {
  const [page, setPage] = useState(currentPage)
  const inStudio = page.split('#')[0].replace(/\/$/, '') === '/studio'

  useEffect(() => {
    const sync = () => setPage(currentPage())
    window.addEventListener('popstate', sync)
    return () => window.removeEventListener('popstate', sync)
  }, [])

  useLayoutEffect(() => {
    document.title = inStudio ? 'Studio Environment — YouTube QnA' : 'YouTube QnA — Studio Edition'
    scrollToDestination()
  }, [page, inStudio])

  const navigate: Navigate = destination => {
    if (page === destination) return scrollToDestination()
    window.history.pushState(null, '', destination)
    setPage(destination)
  }

  return { inStudio, navigate }
}
