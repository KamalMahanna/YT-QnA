import React, { useState, useEffect } from 'react'
import { PanelLeft, CheckCircle2, Clock, AlertTriangle, Menu, X } from 'lucide-react'
import { StickerButton, StickerLabel } from './StickerPrimitives'

interface NavbarProps {
  backendStatus: 'connected' | 'waking' | 'error'
  onToggleSidebar?: () => void
  onAnalyzeAction: () => void
}

const StatusSticker: React.FC<{ backendStatus: 'connected' | 'waking' | 'error' }> = ({
  backendStatus,
}) => {
  if (backendStatus === 'connected') {
    return (
      <StickerLabel tone="sesame" shadow={false}>
        <CheckCircle2 className="w-4 h-4 shrink-0" aria-hidden="true" />
        <span>Live</span>
      </StickerLabel>
    )
  }
  if (backendStatus === 'waking') {
    return (
      <StickerLabel tone="sesame" shadow={false}>
        <Clock className="w-4 h-4 shrink-0" aria-hidden="true" />
        <span>Waking</span>
      </StickerLabel>
    )
  }
  return (
    <StickerLabel tone="ink" shadow={false}>
      <AlertTriangle className="w-4 h-4 shrink-0" aria-hidden="true" />
      <span>Offline</span>
    </StickerLabel>
  )
}

export const Navbar: React.FC<NavbarProps> = ({
  backendStatus,
  onToggleSidebar,
  onAnalyzeAction,
}) => {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)

  useEffect(() => {
    if (!mobileMenuOpen) return
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMobileMenuOpen(false)
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [mobileMenuOpen])

  const scrollTo = (id: string) => {
    setMobileMenuOpen(false)
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' })
  }

  return (
    <>
      <header className="sticky top-0 z-40 w-full h-[80px] bg-paper">
        <div className="max-w-[1200px] mx-auto h-full px-4 md:px-6 flex items-center justify-between gap-4">
          {/* Left: Sidebar Toggle + Bold 30px Wordmark + Nav Links */}
          <div className="flex items-center gap-4 md:gap-6">
            {onToggleSidebar && (
              <StickerButton
                size="sm"
                variant="primary"
                onClick={onToggleSidebar}
                aria-label="Toggle Sidebar"
                title="Toggle Sidebar"
                className="hidden md:inline-flex px-3 py-2.5"
              >
                <PanelLeft className="w-4 h-4" aria-hidden="true" />
              </StickerButton>
            )}

            <button
              type="button"
              onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
              className="font-display text-[30px] leading-none text-ink tracking-tight cursor-pointer text-left"
            >
              YouTube QnA
            </button>

            <nav aria-label="Primary" className="hidden md:flex items-center gap-6">
              <button
                type="button"
                onClick={() => scrollTo('storyline')}
                className="font-sans font-extrabold text-[16px] text-ink hover:underline decoration-[3px] underline-offset-4 cursor-pointer"
              >
                Storyline
              </button>
              <button
                type="button"
                onClick={() => scrollTo('architecture')}
                className="font-sans font-extrabold text-[16px] text-ink hover:underline decoration-[3px] underline-offset-4 cursor-pointer"
              >
                Architecture
              </button>
              <button
                type="button"
                onClick={() => scrollTo('studio-workspace')}
                className="font-sans font-extrabold text-[16px] text-ink hover:underline decoration-[3px] underline-offset-4 cursor-pointer"
              >
                Studio
              </button>
            </nav>
          </div>

          {/* Right: Desktop Status + Primary Sticker CTA; Mobile Menu Button */}
          <div className="hidden md:flex items-center gap-4">
            <StatusSticker backendStatus={backendStatus} />
            <StickerButton variant="primary" onClick={onAnalyzeAction}>
              Analyze Video
            </StickerButton>
          </div>

          <div className="flex md:hidden items-center gap-2">
            <StickerButton
              size="sm"
              variant="primary"
              onClick={() => setMobileMenuOpen(true)}
              aria-expanded={mobileMenuOpen}
              aria-label="Open navigation menu"
            >
              <Menu className="w-4 h-4" aria-hidden="true" />
              <span>Menu</span>
            </StickerButton>
          </div>
        </div>
      </header>

      {/* Full Orange Mobile Navigation Panel */}
      {mobileMenuOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Navigation Menu"
          className="fixed inset-0 z-50 bg-paper text-ink flex flex-col justify-between p-6 md:hidden overflow-y-auto"
        >
          <div className="flex items-center justify-between gap-4">
            <span className="font-display text-[30px] leading-none text-ink">
              YouTube QnA
            </span>
            <StickerButton
              size="sm"
              variant="primary"
              onClick={() => setMobileMenuOpen(false)}
              aria-label="Close navigation menu"
            >
              <X className="w-4 h-4" aria-hidden="true" />
              <span>Close</span>
            </StickerButton>
          </div>

          <nav aria-label="Mobile Navigation" className="flex flex-col items-start gap-5 my-8">
            <button
              type="button"
              onClick={() => {
                setMobileMenuOpen(false)
                window.scrollTo({ top: 0, behavior: 'smooth' })
              }}
              className="font-display text-[44px] leading-[1.05] text-ink text-left cursor-pointer"
            >
              Overview
            </button>
            <button
              type="button"
              onClick={() => scrollTo('storyline')}
              className="font-display text-[44px] leading-[1.05] text-ink text-left cursor-pointer"
            >
              Storyline
            </button>
            <button
              type="button"
              onClick={() => scrollTo('architecture')}
              className="font-display text-[44px] leading-[1.05] text-ink text-left cursor-pointer"
            >
              Architecture
            </button>
            <button
              type="button"
              onClick={() => scrollTo('studio-workspace')}
              className="font-display text-[44px] leading-[1.05] text-ink text-left cursor-pointer"
            >
              Studio
            </button>
            {onToggleSidebar && (
              <button
                type="button"
                onClick={() => {
                  setMobileMenuOpen(false)
                  onToggleSidebar()
                }}
                className="font-display text-[44px] leading-[1.05] text-ink text-left cursor-pointer"
              >
                Sessions
              </button>
            )}
          </nav>

          <div className="flex flex-col gap-4 pt-4 border-t-[3px] border-ink">
            <div className="flex items-center justify-between">
              <span className="font-sans font-extrabold text-[14px] uppercase tracking-[0.06em] text-ink">
                Server Status
              </span>
              <StatusSticker backendStatus={backendStatus} />
            </div>
            <StickerButton
              variant="primary"
              className="w-full"
              onClick={() => {
                setMobileMenuOpen(false)
                onAnalyzeAction()
              }}
            >
              Analyze Video
            </StickerButton>
          </div>
        </div>
      )}
    </>
  )
}
