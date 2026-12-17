import { useRef, useState } from 'react'
import { ArrowRight, Clipboard, Link2, X } from 'lucide-react'

export interface VideoInputProps {
  value: string
  onChange: (value: string) => void
  onSubmit: (value: string, force: boolean) => boolean
  error: string
  inStudio?: boolean
}

export function VideoInput({ value, onChange, onSubmit, error, inStudio }: VideoInputProps) {
  const [force, setForce] = useState(false)
  const [pasteFailed, setPasteFailed] = useState(false)
  const field = useRef<HTMLTextAreaElement>(null)

  const paste = async () => {
    try {
      const text = (await navigator.clipboard.readText()).trim()
      onChange(text)
      setPasteFailed(!text)
    } catch {
      setPasteFailed(true)
    }
    field.current?.focus()
  }

  return (
    <form
      className="text-left"
      onSubmit={event => {
        event.preventDefault()
        if (!value.trim()) {
          setPasteFailed(true)
          field.current?.focus()
        } else if (onSubmit(value, force)) setForce(false)
        else field.current?.focus()
      }}
    >
      <div className="flex flex-col sm:flex-row gap-2 sm:items-center rounded-[20px] border-[3px] border-ink bg-cream shadow-hard p-2 focus-within:ring-4 ring-sesame">
        <div className="min-w-0 flex flex-1 gap-2 sm:gap-3 items-center pl-2 sm:pl-3">
          <Link2 className="shrink-0 -rotate-45" aria-hidden="true" size={22} />
          <label htmlFor="hero-url-input" className="sr-only">YouTube video links</label>
          <textarea
            ref={field}
            id="hero-url-input"
            value={value}
            onChange={event => {
              onChange(event.target.value)
              setPasteFailed(false)
            }}
            onKeyDown={event => {
              if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault()
                event.currentTarget.form?.requestSubmit()
              }
            }}
            rows={Math.min(4, value.split('\n').length)}
            spellCheck={false}
            autoCapitalize="off"
            placeholder="Paste one or more YouTube links"
            aria-describedby="video-input-help"
            aria-invalid={Boolean(error)}
            className="min-w-0 flex-1 field-sizing-content max-h-32 resize-none text-base sm:text-lg leading-6 font-medium placeholder:text-ink/65 py-2.5 focus-visible:outline-none! focus-visible:shadow-none!"
          />
          <button
            type="button"
            onClick={value ? () => { onChange(''); setForce(false); field.current?.focus() } : paste}
            className="p-2.5 cursor-pointer rounded-xl hover:bg-sesame"
            aria-label={value ? 'Clear links' : 'Paste from clipboard'}
            title={value ? 'Clear links' : 'Paste from clipboard'}
          >
            {value ? <X size={19} /> : <Clipboard size={19} />}
          </button>
        </div>
        <button
          type="submit"
          className="flex items-center justify-center gap-3 font-extrabold text-[17px] bg-ink text-cream rounded-xl min-h-12 sm:min-h-14 px-6 cursor-pointer hover:text-sesame active:translate-y-0.5"
        >
          {inStudio ? 'Add to Studio' : 'Analyze'} <ArrowRight size={19} aria-hidden="true" />
        </button>
      </div>
      <div className="mt-4 flex items-center justify-center flex-wrap gap-x-5 gap-y-2 text-center text-sm font-semibold text-balance">
        <p id="video-input-help">Use spaces, commas or new lines between links.</p>
        {value.trim() && (
          <label className="inline-flex items-center gap-2 font-bold cursor-pointer" title="Fetch the transcript again, even for previously analyzed videos">
            <input type="checkbox" checked={force} onChange={event => setForce(event.target.checked)} className="w-4 h-4 accent-ink" />
            Re-index
          </label>
        )}
      </div>
      {pasteFailed && !value && <p role="status" className="mt-2 text-base text-center">Paste directly into the field using your keyboard or device menu.</p>}
      {error && <p role="alert" className="mt-3 font-bold text-base text-center">{error}</p>}
    </form>
  )
}
