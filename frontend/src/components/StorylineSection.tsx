import { ChevronDown, ListVideo, MessagesSquare, Headphones } from 'lucide-react'

const steps = [
  {
    icon: ListVideo,
    title: 'Add your videos',
    description: 'Paste one link or a whole list. Each video has its own chats, saved in this browser under History.',
    color: 'bg-sesame -rotate-6',
  },
  {
    icon: MessagesSquare,
    title: 'Ask a question',
    description: 'Get answers from the transcript. Click a timestamp to play the moment the answer comes from.',
    color: 'bg-paper rotate-6',
  },
  {
    icon: Headphones,
    title: 'Catch the highlights',
    description: 'Open Summary to read the main points or play them back as a short audio briefing.',
    color: 'bg-sesame -rotate-6',
  },
]

export function StorylineSection() {
  return (
    <>
      <section id="storyline" className="bg-cream border-t-[3px] border-ink px-6 py-14 sm:py-20 text-center">
        <h2 className="font-display text-[clamp(38px,5vw,68px)] leading-none tracking-tight">How it works</h2>
        <div className="max-w-[1110px] mx-auto grid md:grid-cols-3 gap-10 mt-10 sm:mt-14">
          {steps.map(({ icon: Icon, title, description, color }) => (
            <div key={title} className="mx-auto max-w-sm">
              <div className={`mx-auto grid place-items-center border-[3px] border-ink rounded-[20px] shadow-hard size-16 ${color}`}>
                <Icon size={32} strokeWidth={2.4} aria-hidden="true" />
              </div>
              <h3 className="font-display text-[28px] leading-tight my-3 mt-6">{title}</h3>
              <p className="text-[17px] leading-relaxed text-pretty">{description}</p>
            </div>
          ))}
        </div>
      </section>
      <footer className="bg-ink text-cream surface-ink px-6 py-7 text-center">
        <details id="architecture" className="group max-w-2xl mx-auto">
          <summary className="inline-flex items-center gap-2 font-bold text-base cursor-pointer">
            Behind the scenes <ChevronDown size={16} className="group-open:rotate-180" aria-hidden="true" />
          </summary>
          <p className="pt-4 text-base">
            FastAPI retrieves captions or transcribes audio with Whisper. Pinecone keeps each video’s
            transcript separate. Gemini uses relevant passages to answer questions and generate summaries.
          </p>
        </details>
      </footer>
    </>
  )
}
