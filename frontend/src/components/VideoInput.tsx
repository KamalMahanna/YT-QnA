import React, { useState } from 'react'
import { Clipboard, X } from 'lucide-react'
import { StickerButton } from './StickerPrimitives'

export interface VideoInputProps {
  value: string
  onChange: (value: string) => void
  onSubmit: (value: string, force: boolean) => void
  error: string
  inStudio?: boolean
}

export const VideoInput: React.FC<VideoInputProps> = ({
  value, onChange, onSubmit, error, inStudio,
}) => {
  const [force, setForce] = useState(false)
  const [pasteFailed, setPasteFailed] = useState(false)

  const handlePaste = async () => {
    try {
      onChange((await navigator.clipboard.readText()).trim())
      setPasteFailed(false)
    } catch {
      setPasteFailed(true)
      document.getElementById('hero-url-input')?.focus()
    }
  }

  return (
    <form
      className="space-y-3 text-left"
      onSubmit={event => {
        event.preventDefault()
        if (value.trim()) {
          onSubmit(value, force)
          setForce(false)
        }
      }}
    >
      <div className="flex flex-col sm:flex-row gap-3">
        <div className="flex-1 min-w-0 flex items-center gap-2 bg-cream border-[3px] border-ink rounded-[14px] shadow-hard px-3 py-2">
          <label htmlFor="hero-url-input" className="sr-only">YouTube video links</label>
          <textarea
            id="hero-url-input"
            value={value}
            onChange={event => onChange(event.target.value)}
            onKeyDown={event => {
              if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault()
                event.currentTarget.form?.requestSubmit()
              }
            }}
            rows={Math.min(4, value.split('\n').length)}
            placeholder="Paste one or more YouTube links"
            aria-describedby="video-input-help"
            aria-invalid={Boolean(error)}
            className="flex-1 min-w-0 field-sizing-content max-h-32 resize-none bg-transparent text-[16px] text-ink placeholder:text-muted px-1 py-1 rounded-[8px] scroll-mt-28"
          />
          <button
            type="button"
            onClick={value ? () => onChange('') : handlePaste}
            className="inline-flex items-center gap-2 p-2 rounded-[10px] border-[2px] border-ink bg-sesame text-ink text-[14px] font-extrabold hover:bg-paper cursor-pointer"
            aria-label={value ? 'Clear links' : 'Paste'}
            title={value ? 'Clear links' : 'Paste'}
          >
            {value ? <X size={16} /> : <><Clipboard size={16} /><span className="hidden lg:inline">Paste</span></>}
          </button>
        </div>
        <StickerButton variant="secondary" type="submit" disabled={!value.trim()}>
          {inStudio ? 'Add to Studio' : 'Analyze'}
        </StickerButton>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 text-sm font-semibold">
        <p id="video-input-help">Separate links with spaces, commas or new lines.</p>
        <label className="inline-flex items-center gap-2 font-extrabold cursor-pointer">
          <input
            type="checkbox"
            checked={force}
            onChange={event => setForce(event.target.checked)}
            className="w-4 h-4 accent-ink cursor-pointer"
          />
          Re-index
        </label>
      </div>
      {pasteFailed && !value && <p role="status">Paste directly into the field using your keyboard or device menu.</p>}
      {error && <p role="alert" className="font-bold text-base">{error}</p>}
    </form>
  )
}
