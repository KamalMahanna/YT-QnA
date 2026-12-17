import { motion } from 'motion/react'
import { ChevronDown, Play } from 'lucide-react'
import { VideoInput, type VideoInputProps } from './VideoInput'
import { samples } from '../videos'

function HeroStickers() {
  return (
    <div className="pointer-events-none hidden md:block" aria-hidden="true">
      <svg
        viewBox="0 0 180 168"
        className="absolute top-[24%] left-0 w-[14%] -rotate-12 fill-cream stroke-ink"
        strokeWidth="4" strokeLinecap="round" strokeLinejoin="round"
      >
        <path d="M35 49Q19 49 19 65V132Q19 148 35 148H145Q161 148 161 132V65Q161 49 145 49Z" className="fill-ink" />
        <rect x="14" y="43" width="142" height="99" rx="16" />
        <rect x="27" y="56" width="116" height="60" rx="9" className="fill-sesame" />
        <path d="M75 72Q75 68 79 70L104 84Q107 86 104 88L79 102Q75 104 75 100Z" className="fill-ink" />
        <path d="M29 129H139" />
        <circle cx="65" cy="129" r="6" className="fill-paper" />
        <path d="M30 28L23 12M46 28L49 17M16 36L5 31" fill="none" />
        <path d="M144 7Q145 30 165 34Q145 37 144 59Q140 37 123 34Q141 30 144 7Z" />
      </svg>
      <svg
        viewBox="0 0 182 172"
        className="absolute top-0 right-0 w-[14%] rotate-12 fill-cream stroke-ink"
        strokeWidth="4" strokeLinecap="round" strokeLinejoin="round"
      >
        <path d="M46 104Q21 92 21 62Q21 13 90 13Q159 13 159 62Q159 110 89 110L47 137Z" transform="translate(5 6)" className="fill-ink" />
        <path d="M46 104Q21 92 21 62Q21 13 90 13Q159 13 159 62Q159 110 89 110L47 137Z" />
        <g className="fill-ink">
          <ellipse cx="76" cy="52" rx="4" ry="10" />
          <ellipse cx="105" cy="52" rx="4" ry="10" />
        </g>
        <path d="M65 72Q91 98 117 72M60 75L68 68M114 68L122 75" fill="none" />
        <path d="M139 107Q141 132 164 136Q141 140 139 164Q136 140 114 136Q136 132 139 107Z" className="fill-sesame" />
        <path d="M16 17V35M7 26H25M172 88V104M164 96H180" />
      </svg>
    </div>
  )
}

export function HeroSection({ input }: { input: VideoInputProps }) {
  return (
    <section className="max-w-[1200px] mx-auto px-4 sm:px-8 pt-12 sm:pt-[clamp(56px,9vh,124px)] pb-16 sm:pb-[clamp(80px,12vh,150px)] text-center">
      <motion.div
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.35 }}
        className="relative"
      >
        <HeroStickers />
        <h1 className="font-display tracking-tight leading-[0.99] text-[clamp(36px,11.4vw,80px)] md:text-[clamp(60px,8.25vw,104px)]">
          Chat with your<br />
          YouTube <span className="relative inline-block">videos.
            <svg className="absolute -bottom-[0.16em] left-0 w-full h-[0.2em] fill-cream" viewBox="0 0 300 20" preserveAspectRatio="none" aria-hidden="true">
              <path d="M4 13Q126 -8 294 9Q302 11 295 14Q149 6 10 20Q-2 20 4 13Z" />
            </svg>
          </span>
        </h1>
        <p className="mx-auto mt-8 sm:mt-10 max-w-xl text-[17px] sm:text-xl leading-snug font-medium text-balance">
          Ask questions, jump to the right timestamp, or listen to a short summary.
        </p>
      </motion.div>

      <div className="mt-8 sm:mt-10 mx-auto max-w-[720px]">
        <VideoInput {...input} />
        <details className="group mt-5">
          <summary className="inline-flex items-center gap-1.5 cursor-pointer font-extrabold text-base hover:underline underline-offset-4">
            Try an example
            <ChevronDown size={17} aria-hidden="true" className="group-open:rotate-180" />
          </summary>
          <div className="flex flex-wrap justify-center gap-3 pt-4">
            {samples.map(({ id, title }) => (
              <button
                key={id}
                type="button"
                onClick={() => input.onSubmit(id, false)}
                className="flex items-center gap-2 rounded-xl border-2 border-ink px-3 py-2 text-sm font-bold bg-cream hover:bg-sesame shadow-hard-sm cursor-pointer"
              >
                <Play size={14} fill="currentColor" aria-hidden="true" />{title}
              </button>
            ))}
          </div>
        </details>
      </div>
    </section>
  )
}
