import React from 'react'
import {
  PanelLeftClose,
  PanelLeft,
  Home,
  Layers,
  LayoutGrid,
  Clock,
  MessageSquare,
  FileText,
  History,
} from 'lucide-react'

interface SidebarProps {
  isCollapsed: boolean
  setIsCollapsed: (val: boolean) => void
  activeTab: 'timeline' | 'chat' | 'summary'
  setActiveTab: (tab: 'timeline' | 'chat' | 'summary') => void
  videoId: string | null
  recentVideos: string[]
  onSelectVideo: (videoId: string) => void
}

export const Sidebar: React.FC<SidebarProps> = ({
  isCollapsed,
  setIsCollapsed,
  activeTab,
  setActiveTab,
  videoId,
  recentVideos,
  onSelectVideo,
}) => {
  const scrollTo = (id: string) => {
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' })
  }

  const handleSelectTab = (tab: 'timeline' | 'chat' | 'summary') => {
    setActiveTab(tab)
    scrollTo('studio-workspace')
  }

  const itemBase =
    'w-full flex items-center gap-3 px-3 py-2.5 rounded-[14px] text-[15px] font-extrabold border-[3px] transition-colors cursor-pointer'
  const inactiveItem =
    'text-ink border-transparent hover:bg-sesame hover:border-ink'
  const activeItem =
    'bg-ink text-cream border-ink shadow-[4px_4px_0_#2B1608]'

  return (
    <>
      {/* Mobile Backdrop Overlay when expanded on small screens */}
      {!isCollapsed && (
        <div
          onClick={() => setIsCollapsed(true)}
          className="fixed inset-0 bg-ink/60 z-40 md:hidden"
          aria-hidden="true"
        />
      )}

      {/* Solid Cream Sidebar Panel with 3px Brown Right Border */}
      <aside
        aria-label="Studio Sidebar"
        className={`fixed top-0 bottom-0 left-0 z-50 flex flex-col justify-between bg-cream text-ink border-r-[3px] border-ink transition-[width,transform] duration-200 ease-out motion-reduce:transition-none ${
          isCollapsed
            ? '-translate-x-full md:translate-x-0 md:w-16'
            : 'w-64 translate-x-0'
        }`}
      >
        <div className="flex flex-col overflow-y-auto">
          {/* Top Header & Brand */}
          <div className="flex items-center justify-between p-3.5 border-b-[3px] border-ink min-h-[80px]">
            {!isCollapsed ? (
              <button
                type="button"
                onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
                className="flex flex-col items-start text-left cursor-pointer"
              >
                <span className="font-display text-[22px] leading-none text-ink">
                  YouTube QnA
                </span>
                <span className="text-[14px] font-extrabold uppercase tracking-[0.06em] text-muted mt-1">
                  Studio
                </span>
              </button>
            ) : (
              <button
                type="button"
                onClick={() => setIsCollapsed(false)}
                className="w-full flex items-center justify-center font-display text-[20px] leading-none text-ink cursor-pointer"
                title="Expand Sidebar"
                aria-label="Expand Sidebar"
              >
                YQ
              </button>
            )}

            {!isCollapsed && (
              <button
                type="button"
                onClick={() => setIsCollapsed(true)}
                className="p-2 rounded-[14px] border-[3px] border-ink bg-sesame text-ink hover:bg-paper transition-colors cursor-pointer"
                title="Collapse Sidebar"
                aria-label="Collapse Sidebar"
              >
                <PanelLeftClose className="w-4 h-4" aria-hidden="true" />
              </button>
            )}
          </div>

          {/* Navigation Links */}
          <div className="p-2.5 space-y-1.5">
            {!isCollapsed && (
              <span className="px-2.5 py-1 text-[14px] font-extrabold tracking-[0.06em] uppercase text-muted block">
                Navigation
              </span>
            )}

            <button
              type="button"
              onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
              className={`${itemBase} ${inactiveItem} ${isCollapsed ? 'justify-center px-2' : ''}`}
              title="Overview"
            >
              <Home className="w-4 h-4 shrink-0" aria-hidden="true" />
              {!isCollapsed && <span>Overview</span>}
            </button>

            <button
              type="button"
              onClick={() => scrollTo('storyline')}
              className={`${itemBase} ${inactiveItem} ${isCollapsed ? 'justify-center px-2' : ''}`}
              title="Architecture"
            >
              <Layers className="w-4 h-4 shrink-0" aria-hidden="true" />
              {!isCollapsed && <span>Architecture</span>}
            </button>

            <button
              type="button"
              onClick={() => scrollTo('studio-workspace')}
              className={`${itemBase} ${inactiveItem} ${isCollapsed ? 'justify-center px-2' : ''}`}
              title="Studio Workspace"
            >
              <LayoutGrid className="w-4 h-4 shrink-0" aria-hidden="true" />
              {!isCollapsed && <span>Studio Workspace</span>}
            </button>
          </div>

          {/* Studio Modes */}
          <div className="p-2.5 space-y-1.5 border-t-[3px] border-ink mt-1">
            {!isCollapsed && (
              <span className="px-2.5 py-1 text-[14px] font-extrabold tracking-[0.06em] uppercase text-muted block">
                Studio Modes
              </span>
            )}

            <button
              type="button"
              onClick={() => handleSelectTab('timeline')}
              className={`${itemBase} ${
                activeTab === 'timeline' ? activeItem : inactiveItem
              } ${isCollapsed ? 'justify-center px-2' : ''}`}
              title="Storyline Beats"
            >
              <Clock className="w-4 h-4 shrink-0" aria-hidden="true" />
              {!isCollapsed && <span>Storyline Beats</span>}
            </button>

            <button
              type="button"
              onClick={() => handleSelectTab('chat')}
              className={`${itemBase} ${
                activeTab === 'chat' ? activeItem : inactiveItem
              } ${isCollapsed ? 'justify-center px-2' : ''}`}
              title="Interactive Q&A"
            >
              <MessageSquare className="w-4 h-4 shrink-0" aria-hidden="true" />
              {!isCollapsed && <span>Interactive Q&A</span>}
            </button>

            <button
              type="button"
              onClick={() => handleSelectTab('summary')}
              className={`${itemBase} ${
                activeTab === 'summary' ? activeItem : inactiveItem
              } ${isCollapsed ? 'justify-center px-2' : ''}`}
              title="Summary & Audio"
            >
              <FileText className="w-4 h-4 shrink-0" aria-hidden="true" />
              {!isCollapsed && <span>Summary & Audio</span>}
            </button>
          </div>

          {/* Recent Video Sessions */}
          {!isCollapsed && recentVideos && recentVideos.length > 0 && (
            <div className="p-2.5 space-y-1.5 border-t-[3px] border-ink mt-1">
              <span className="px-2.5 py-1 text-[14px] font-extrabold tracking-[0.06em] uppercase text-muted block">
                Recent Sessions
              </span>
              <div className="space-y-1 max-h-40 overflow-y-auto">
                {recentVideos.slice(0, 4).map((vid) => (
                  <button
                    key={vid}
                    type="button"
                    onClick={() => {
                      onSelectVideo(vid)
                      scrollTo('studio-workspace')
                    }}
                    className={`w-full flex items-center gap-2 px-3 py-2 rounded-[14px] text-[14px] font-extrabold tabular-nums text-left truncate border-[3px] transition-colors cursor-pointer ${
                      videoId === vid
                        ? 'bg-ink text-cream border-ink'
                        : 'bg-sesame/70 text-ink border-transparent hover:border-ink hover:bg-sesame'
                    }`}
                  >
                    <History className="w-4 h-4 shrink-0" aria-hidden="true" />
                    <span className="truncate">{vid}</span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Footer: Expand Toggle on Desktop */}
        {isCollapsed && (
          <div className="p-2.5 border-t-[3px] border-ink hidden md:block">
            <button
              type="button"
              onClick={() => setIsCollapsed(false)}
              className="w-full flex items-center justify-center p-2.5 rounded-[14px] border-[3px] border-ink bg-sesame text-ink hover:bg-paper transition-colors cursor-pointer"
              title="Expand Sidebar"
              aria-label="Expand Sidebar"
            >
              <PanelLeft className="w-4 h-4" aria-hidden="true" />
            </button>
          </div>
        )}
      </aside>
    </>
  )
}
