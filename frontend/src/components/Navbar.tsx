import { ArrowUpRight, Settings } from 'lucide-react'
import type { Navigate } from '../navigation'
import { StickerButton } from './StickerPrimitives'

interface NavbarProps {
  navigate: Navigate
  hasVideos?: boolean
  openSettings?: () => void
}

export function Navbar({ navigate, hasVideos, openSettings }: NavbarProps) {
  return (
    <header className="max-w-[1280px] mx-auto px-4 sm:px-8 flex items-center justify-between gap-2 h-18 sm:h-22">
      <div className="flex items-center gap-3 sm:gap-5">
        <button
          onClick={() => navigate('/')}
          aria-label="YouTube QnA home"
          className="group flex items-center gap-2.5 font-display text-[22px] sm:text-[30px] tracking-tight leading-none cursor-pointer"
        >
          <svg viewBox="0 0 44 44" aria-hidden="true" className="w-8 sm:w-10 -rotate-6 transition-transform group-hover:rotate-0">
            <path fill="currentColor" d="M3 13Q3 3 13 3H31Q41 3 41 13V24Q41 34 31 34H20L10 41Q8 42 8 39V33Q3 31 3 24Z" />
            <path className="fill-cream" d="M17 12Q17 10 19 11L30 17Q32 18 30 20L19 26Q17 27 17 25Z" />
          </svg>
          YouTube QnA
        </button>
        {openSettings && (
          <h1 className="border-l-2 border-ink/40 pl-3 sm:pl-5 font-extrabold text-lg sm:text-xl leading-tight">
            Studio<span className="sr-only"> Environment</span>
          </h1>
        )}
      </div>

      {openSettings ? (
        <button
          type="button"
          aria-label="Studio settings"
          onClick={openSettings}
          className="flex items-center gap-2 p-2 font-bold text-base rounded-xl hover:bg-ink/10 cursor-pointer"
        >
          <Settings size={21} aria-hidden="true" />
          <span className="hidden sm:inline">Settings</span>
        </button>
      ) : (
        <nav aria-label="Main" className="flex items-center gap-7">
          <button
            onClick={() => navigate('/#storyline')}
            className="hidden sm:block font-extrabold text-base hover:underline underline-offset-4 cursor-pointer"
          >
            How it works
          </button>
          <StickerButton size="sm" onClick={() => navigate('/studio')}>
            {hasVideos && <span className="hidden sm:inline">Resume</span>} Studio <ArrowUpRight size={17} aria-hidden="true" />
          </StickerButton>
        </nav>
      )}
    </header>
  )
}
