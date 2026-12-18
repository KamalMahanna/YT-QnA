import { useEffect, useRef, type ReactNode } from 'react'
import { X } from 'lucide-react'

export function StudioDialog({ title, onClose, children }: {
  title: string
  onClose: () => void
  children: ReactNode
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = ref.current!
    dialog.showModal()
    dialog.querySelector<HTMLElement>('textarea, input')?.focus()
    return () => dialog.close()
  }, [])

  return (
    <dialog
      ref={ref}
      aria-labelledby="dialog-title"
      onCancel={onClose}
      className="m-auto p-5 sm:p-8 max-h-[90dvh] w-[min(94vw,680px)] bg-cream text-ink border-[3px] border-ink rounded-[24px] shadow-hard backdrop:bg-ink/60"
    >
      <div className="flex items-center justify-between gap-2 mb-6">
        <h2 id="dialog-title" className="font-display text-3xl">{title}</h2>
        <button onClick={onClose} aria-label="Close" className="p-2 rounded-lg hover:bg-sesame cursor-pointer">
          <X size={22} />
        </button>
      </div>
      {children}
    </dialog>
  )
}
