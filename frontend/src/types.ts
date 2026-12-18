export interface SourceCitation {
  source_idx: number
  start: number
  timestamp: string
  url: string
  snippet: string
  video_id?: string
  video_number?: number
  text?: string
}

export interface TokenUsage {
  prompt_token_count?: number
  candidates_token_count?: number
  total_token_count?: number
}

export interface ChatMessage {
  id: string
  role: 'user' | 'model'
  text: string
  sourceIds?: string[]
  sources?: SourceCitation[]
  cached?: boolean
  usage?: TokenUsage
  createdAt: number
}

export interface VideoStatus {
  status: 'not_indexed' | 'processing' | 'ready' | 'failed'
  stage?: string
  error?: string
  chunk_count?: number
  cached?: boolean
}
