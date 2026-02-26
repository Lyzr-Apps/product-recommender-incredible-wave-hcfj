'use client'

import React, { useState, useEffect, useRef, useCallback } from 'react'
import { callAIAgent, extractText } from '@/lib/aiAgent'
import { uploadAndTrainDocument, getDocuments, deleteDocuments, validateFile, useRAGKnowledgeBase } from '@/lib/ragKnowledgeBase'
import { IoSend, IoAdd, IoChevronBack, IoChevronForward, IoTrash, IoCloudUpload, IoDocument, IoChatbubbles, IoSparkles, IoClose, IoMenu } from 'react-icons/io5'
import { Card, CardHeader, CardTitle, CardContent, CardDescription } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Switch } from '@/components/ui/switch'

const AGENT_ID = '69a07fb237338bab9db7e030'
const RAG_ID = '69a07f9ef572c99c0ffb7852'

const THEME_VARS = {
  '--background': '35 29% 95%',
  '--foreground': '30 22% 14%',
  '--card': '35 29% 92%',
  '--card-foreground': '30 22% 14%',
  '--primary': '27 61% 26%',
  '--primary-foreground': '35 29% 98%',
  '--secondary': '35 20% 88%',
  '--secondary-foreground': '30 22% 18%',
  '--accent': '43 75% 38%',
  '--accent-foreground': '35 29% 98%',
  '--muted': '35 15% 85%',
  '--muted-foreground': '30 20% 45%',
  '--border': '27 61% 26%',
  '--input': '35 15% 75%',
  '--ring': '27 61% 26%',
  '--radius': '0.5rem',
  '--sidebar-background': '35 25% 90%',
  '--sidebar-foreground': '30 22% 14%',
  '--sidebar-border': '35 20% 85%',
  '--sidebar-primary': '27 61% 26%',
  '--sidebar-accent': '35 20% 85%',
} as React.CSSProperties

// --- Types ---

interface Recommendation {
  product_name?: string
  description?: string
  key_features?: string[]
  fit_reasoning?: string
}

interface ParsedAgentResponse {
  response_text: string
  recommendations: Recommendation[]
  is_clarifying: boolean
}

interface ChatMessage {
  id: string
  role: 'user' | 'assistant' | 'error'
  content: string
  recommendations: Recommendation[]
  is_clarifying: boolean
  timestamp: number
}

interface Conversation {
  id: string
  title: string
  messages: ChatMessage[]
  sessionId: string
  createdAt: number
  updatedAt: number
}

// --- Sample Data ---

const SAMPLE_CONVERSATIONS: Conversation[] = [
  {
    id: 'sample-1',
    title: 'Email marketing for startup',
    sessionId: 'sample-session-1',
    createdAt: Date.now() - 86400000,
    updatedAt: Date.now() - 86400000,
    messages: [
      {
        id: 's1-m1',
        role: 'user',
        content: 'I need an email marketing tool for my startup',
        recommendations: [],
        is_clarifying: false,
        timestamp: Date.now() - 86400000,
      },
      {
        id: 's1-m2',
        role: 'assistant',
        content: 'Based on your startup needs, here are some great email marketing solutions that balance features with affordability:',
        recommendations: [
          {
            product_name: 'StartMail Pro',
            description: 'An affordable email marketing platform designed specifically for startups and small businesses.',
            key_features: ['Drag-and-drop editor', 'A/B testing', 'Analytics dashboard'],
            fit_reasoning: 'Perfect for startups with its free tier up to 500 subscribers and easy-to-use interface.',
          },
          {
            product_name: 'GrowthMailer',
            description: 'Scalable email marketing with built-in automation workflows.',
            key_features: ['Automation sequences', 'Segmentation', 'CRM integration'],
            fit_reasoning: 'Grows with your startup from day one with flexible pricing based on usage.',
          },
        ],
        is_clarifying: false,
        timestamp: Date.now() - 86400000 + 5000,
      },
    ],
  },
  {
    id: 'sample-2',
    title: 'Compare top plans',
    sessionId: 'sample-session-2',
    createdAt: Date.now() - 172800000,
    updatedAt: Date.now() - 172800000,
    messages: [
      {
        id: 's2-m1',
        role: 'user',
        content: 'Compare your top plans',
        recommendations: [],
        is_clarifying: false,
        timestamp: Date.now() - 172800000,
      },
      {
        id: 's2-m2',
        role: 'assistant',
        content: 'I would be happy to help you compare our plans. Could you tell me a bit more about your needs so I can give you the most relevant comparison?',
        recommendations: [],
        is_clarifying: true,
        timestamp: Date.now() - 172800000 + 5000,
      },
    ],
  },
]

const STARTER_PROMPTS = [
  'What solutions do you offer for small teams?',
  'Compare your top plans',
  'I need an email marketing tool for my startup',
  "What's your best plan for enterprise?",
]

// --- Helpers ---

function generateId(): string {
  return Date.now().toString(36) + Math.random().toString(36).substring(2, 9)
}

function parseAgentResponse(result: any): ParsedAgentResponse {
  const fallback: ParsedAgentResponse = {
    response_text: '',
    recommendations: [],
    is_clarifying: false,
  }

  if (!result) return fallback

  let agentResult = result?.response?.result
  let parsed = agentResult

  if (typeof agentResult === 'string') {
    try {
      parsed = JSON.parse(agentResult)
    } catch {
      // Try extractText as fallback
      const textFallback = extractText(result?.response ?? {})
      return { ...fallback, response_text: textFallback || agentResult }
    }
  }

  if (parsed && typeof parsed === 'object') {
    return {
      response_text: parsed?.response_text ?? parsed?.text ?? result?.response?.message ?? '',
      recommendations: Array.isArray(parsed?.recommendations) ? parsed.recommendations : [],
      is_clarifying: parsed?.is_clarifying ?? false,
    }
  }

  // Last resort: try extractText
  const textFallback = extractText(result?.response ?? {})
  return { ...fallback, response_text: textFallback || '' }
}

function formatTimestamp(ts: number): string {
  const d = new Date(ts)
  const now = new Date()
  const diffMs = now.getTime() - d.getTime()
  const diffDays = Math.floor(diffMs / 86400000)

  if (diffDays === 0) {
    return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
  }
  if (diffDays === 1) return 'Yesterday'
  if (diffDays < 7) return `${diffDays} days ago`
  return d.toLocaleDateString([], { month: 'short', day: 'numeric' })
}

function renderMarkdown(text: string) {
  if (!text) return null
  return (
    <div className="space-y-1.5">
      {text.split('\n').map((line, i) => {
        if (line.startsWith('### '))
          return <h4 key={i} className="font-semibold text-sm mt-3 mb-1">{line.slice(4)}</h4>
        if (line.startsWith('## '))
          return <h3 key={i} className="font-semibold text-base mt-3 mb-1">{line.slice(3)}</h3>
        if (line.startsWith('# '))
          return <h2 key={i} className="font-bold text-lg mt-4 mb-2">{line.slice(2)}</h2>
        if (line.startsWith('- ') || line.startsWith('* '))
          return <li key={i} className="ml-4 list-disc text-sm">{formatInline(line.slice(2))}</li>
        if (/^\d+\.\s/.test(line))
          return <li key={i} className="ml-4 list-decimal text-sm">{formatInline(line.replace(/^\d+\.\s/, ''))}</li>
        if (!line.trim()) return <div key={i} className="h-1" />
        return <p key={i} className="text-sm leading-relaxed">{formatInline(line)}</p>
      })}
    </div>
  )
}

function formatInline(text: string) {
  const parts = text.split(/\*\*(.*?)\*\*/g)
  if (parts.length === 1) return text
  return parts.map((part, i) =>
    i % 2 === 1 ? <strong key={i} className="font-semibold">{part}</strong> : part
  )
}

// --- Conversation Storage ---

function loadConversations(): Conversation[] {
  if (typeof window === 'undefined') return []
  try {
    const stored = localStorage.getItem('product_advisor_conversations')
    if (stored) {
      const parsed = JSON.parse(stored)
      return Array.isArray(parsed) ? parsed : []
    }
  } catch { /* ignore */ }
  return []
}

function saveConversations(convos: Conversation[]) {
  if (typeof window === 'undefined') return
  try {
    localStorage.setItem('product_advisor_conversations', JSON.stringify(convos))
  } catch { /* ignore */ }
}

// --- Sub-Components ---

function TypingIndicator() {
  return (
    <div className="flex items-start gap-3 px-4 py-3">
      <div className="w-8 h-8 rounded-full flex items-center justify-center shrink-0" style={{ backgroundColor: 'hsl(27, 61%, 26%)' }}>
        <IoSparkles className="w-4 h-4" style={{ color: 'hsl(35, 29%, 98%)' }} />
      </div>
      <div className="bg-card border border-border/30 rounded-xl px-4 py-3 shadow-sm">
        <div className="flex gap-1.5 items-center h-5">
          <span className="w-2 h-2 rounded-full bg-muted-foreground/50 animate-bounce" style={{ animationDelay: '0ms' }} />
          <span className="w-2 h-2 rounded-full bg-muted-foreground/50 animate-bounce" style={{ animationDelay: '150ms' }} />
          <span className="w-2 h-2 rounded-full bg-muted-foreground/50 animate-bounce" style={{ animationDelay: '300ms' }} />
        </div>
      </div>
    </div>
  )
}

function RecommendationCard({ rec }: { rec: Recommendation }) {
  return (
    <Card className="mt-3 border-border/40 shadow-md hover:shadow-lg transition-shadow duration-200">
      <CardHeader className="pb-2 pt-4 px-4">
        <CardTitle className="text-base font-serif">{rec?.product_name ?? 'Unnamed Product'}</CardTitle>
        <CardDescription className="text-xs mt-1">{rec?.description ?? ''}</CardDescription>
      </CardHeader>
      <CardContent className="px-4 pb-4 space-y-2">
        {Array.isArray(rec?.key_features) && rec.key_features.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {rec.key_features.map((feat, i) => (
              <Badge key={i} variant="secondary" className="text-xs font-normal">{feat}</Badge>
            ))}
          </div>
        )}
        {rec?.fit_reasoning && (
          <p className="text-xs text-muted-foreground italic leading-relaxed mt-1">
            {rec.fit_reasoning}
          </p>
        )}
      </CardContent>
    </Card>
  )
}

function WelcomeScreen({ onPromptClick }: { onPromptClick: (prompt: string) => void }) {
  return (
    <div className="flex-1 flex items-center justify-center p-6">
      <div className="max-w-lg w-full text-center space-y-6">
        <div className="space-y-2">
          <div className="mx-auto w-14 h-14 rounded-full flex items-center justify-center mb-4" style={{ backgroundColor: 'hsl(27, 61%, 26%)' }}>
            <IoSparkles className="w-7 h-7" style={{ color: 'hsl(35, 29%, 98%)' }} />
          </div>
          <h2 className="text-2xl font-serif font-bold text-foreground">Welcome to Product Advisor</h2>
          <p className="text-muted-foreground text-sm leading-relaxed max-w-md mx-auto">
            I help you find the perfect product for your needs. Tell me what you are looking for, and I will search our catalog to find the best match.
          </p>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          {STARTER_PROMPTS.map((prompt, i) => (
            <button
              key={i}
              onClick={() => onPromptClick(prompt)}
              className="text-left p-4 rounded-lg border border-border/40 bg-card hover:bg-secondary/60 hover:shadow-md transition-all duration-200 text-sm text-foreground leading-relaxed"
            >
              {prompt}
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}

function MessageBubble({ message }: { message: ChatMessage }) {
  const isUser = message.role === 'user'
  const isError = message.role === 'error'

  if (isError) {
    return (
      <div className="flex justify-center px-4 py-2">
        <div className="bg-red-50 border border-red-200 text-red-700 rounded-lg px-4 py-2 text-sm max-w-md text-center">
          {message.content || 'Something went wrong. Please try again.'}
        </div>
      </div>
    )
  }

  if (isUser) {
    return (
      <div className="flex justify-end px-4 py-2">
        <div className="max-w-[75%] rounded-2xl rounded-br-md px-4 py-3 text-sm leading-relaxed shadow-sm" style={{ backgroundColor: 'hsl(27, 61%, 26%)', color: 'hsl(35, 29%, 98%)' }}>
          {message.content}
        </div>
      </div>
    )
  }

  // Assistant message
  return (
    <div className="flex items-start gap-3 px-4 py-2">
      <div className="w-8 h-8 rounded-full flex items-center justify-center shrink-0 mt-1" style={{ backgroundColor: 'hsl(27, 61%, 26%)' }}>
        <IoSparkles className="w-4 h-4" style={{ color: 'hsl(35, 29%, 98%)' }} />
      </div>
      <div className="max-w-[80%] space-y-1">
        <div className="bg-card border border-border/30 rounded-2xl rounded-bl-md px-4 py-3 shadow-sm">
          {renderMarkdown(message.content)}
        </div>
        {Array.isArray(message.recommendations) && message.recommendations.length > 0 && (
          <div className="space-y-2 pl-1">
            {message.recommendations.map((rec, i) => (
              <RecommendationCard key={i} rec={rec} />
            ))}
          </div>
        )}
      </div>
    </div>
  )
}

function KnowledgeBasePanel({ isOpen, onClose }: { isOpen: boolean; onClose: () => void }) {
  const { documents, loading, error, fetchDocuments, uploadDocument, removeDocuments } = useRAGKnowledgeBase()
  const fileInputRef = useRef<HTMLInputElement>(null)
  const [uploadStatus, setUploadStatus] = useState<string | null>(null)
  const [uploadError, setUploadError] = useState<string | null>(null)

  useEffect(() => {
    if (isOpen) {
      fetchDocuments(RAG_ID)
    }
  }, [isOpen])

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return

    const validation = validateFile(file)
    if (!validation.valid) {
      setUploadError(validation.error ?? 'Invalid file type')
      return
    }

    setUploadStatus('Uploading...')
    setUploadError(null)

    const result = await uploadDocument(RAG_ID, file)
    if (result.success) {
      setUploadStatus('File uploaded and training started')
      setTimeout(() => setUploadStatus(null), 3000)
    } else {
      setUploadError(result.error ?? 'Upload failed')
      setUploadStatus(null)
    }

    if (fileInputRef.current) {
      fileInputRef.current.value = ''
    }
  }

  const handleDelete = async (fileName: string) => {
    if (!fileName) return
    await removeDocuments(RAG_ID, [fileName])
  }

  if (!isOpen) return null

  const docList = Array.isArray(documents) ? documents : []

  return (
    <div className="absolute inset-0 z-50 flex">
      <div className="absolute inset-0 bg-black/30" onClick={onClose} />
      <div className="relative ml-auto w-full max-w-md bg-background border-l border-border shadow-xl flex flex-col">
        <div className="flex items-center justify-between p-4 border-b border-border">
          <h3 className="font-serif font-semibold text-foreground">Knowledge Base</h3>
          <Button variant="ghost" size="icon" onClick={onClose}>
            <IoClose className="w-5 h-5" />
          </Button>
        </div>

        <div className="p-4 border-b border-border/50 space-y-3">
          <p className="text-xs text-muted-foreground">Upload product catalogs (PDF, DOCX, TXT) to improve recommendations.</p>
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx,.txt"
            onChange={handleFileUpload}
            className="hidden"
          />
          <Button
            variant="outline"
            className="w-full gap-2 text-sm"
            onClick={() => fileInputRef.current?.click()}
            disabled={loading}
          >
            <IoCloudUpload className="w-4 h-4" />
            Upload Document
          </Button>
          {uploadStatus && (
            <p className="text-xs text-green-700 bg-green-50 border border-green-200 rounded px-3 py-1.5">{uploadStatus}</p>
          )}
          {uploadError && (
            <p className="text-xs text-red-700 bg-red-50 border border-red-200 rounded px-3 py-1.5">{uploadError}</p>
          )}
          {error && (
            <p className="text-xs text-red-700 bg-red-50 border border-red-200 rounded px-3 py-1.5">{error}</p>
          )}
        </div>

        <ScrollArea className="flex-1">
          <div className="p-4 space-y-2">
            {loading && docList.length === 0 && (
              <div className="space-y-2">
                {[1, 2, 3].map((n) => (
                  <div key={n} className="animate-pulse bg-muted rounded-lg h-12" />
                ))}
              </div>
            )}
            {!loading && docList.length === 0 && (
              <div className="text-center py-8 text-muted-foreground">
                <IoDocument className="w-10 h-10 mx-auto mb-2 opacity-40" />
                <p className="text-sm">No documents uploaded yet</p>
              </div>
            )}
            {docList.map((doc, i) => (
              <div key={doc?.id ?? i} className="flex items-center gap-3 p-3 rounded-lg border border-border/30 bg-card">
                <IoDocument className="w-5 h-5 text-muted-foreground shrink-0" />
                <div className="flex-1 min-w-0">
                  <p className="text-sm font-medium truncate">{doc?.fileName ?? 'Unknown'}</p>
                  {doc?.status && (
                    <Badge variant={doc.status === 'active' ? 'default' : 'secondary'} className="text-[10px] mt-1">
                      {doc.status}
                    </Badge>
                  )}
                </div>
                <Button
                  variant="ghost"
                  size="icon"
                  className="shrink-0 text-muted-foreground hover:text-red-600"
                  onClick={() => handleDelete(doc?.fileName ?? '')}
                  disabled={loading}
                >
                  <IoTrash className="w-4 h-4" />
                </Button>
              </div>
            ))}
          </div>
        </ScrollArea>
      </div>
    </div>
  )
}

// --- ErrorBoundary ---

class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { hasError: boolean; error: string }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props)
    this.state = { hasError: false, error: '' }
  }
  static getDerivedStateFromError(error: Error) {
    return { hasError: true, error: error.message }
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen flex items-center justify-center bg-background text-foreground">
          <div className="text-center p-8 max-w-md">
            <h2 className="text-xl font-semibold mb-2">Something went wrong</h2>
            <p className="text-muted-foreground mb-4 text-sm">{this.state.error}</p>
            <button
              onClick={() => this.setState({ hasError: false, error: '' })}
              className="px-4 py-2 bg-primary text-primary-foreground rounded-md text-sm"
            >
              Try again
            </button>
          </div>
        </div>
      )
    }
    return this.props.children
  }
}

// --- Main Page ---

export default function Page() {
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [activeConvoId, setActiveConvoId] = useState<string | null>(null)
  const [inputValue, setInputValue] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [kbOpen, setKbOpen] = useState(false)
  const [sampleMode, setSampleMode] = useState(false)
  const [activeAgentId, setActiveAgentId] = useState<string | null>(null)
  const [mounted, setMounted] = useState(false)

  const messagesEndRef = useRef<HTMLDivElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  // Initialize from localStorage
  useEffect(() => {
    setMounted(true)
    const stored = loadConversations()
    if (stored.length > 0) {
      setConversations(stored)
    }
  }, [])

  // Save conversations whenever they change
  useEffect(() => {
    if (mounted && !sampleMode) {
      saveConversations(conversations)
    }
  }, [conversations, mounted, sampleMode])

  // Auto-scroll on new messages
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [conversations, activeConvoId, isLoading])

  // Responsive sidebar - collapse on small screens
  useEffect(() => {
    const handleResize = () => {
      if (window.innerWidth >= 768) {
        // Keep sidebar state on desktop
      } else {
        setSidebarOpen(false)
      }
    }
    window.addEventListener('resize', handleResize)
    return () => window.removeEventListener('resize', handleResize)
  }, [])

  const displayConversations = sampleMode ? SAMPLE_CONVERSATIONS : conversations

  const activeConvo = displayConversations.find((c) => c.id === activeConvoId) ?? null
  const messages = activeConvo?.messages ?? []

  const createNewConversation = useCallback(() => {
    if (sampleMode) {
      setSampleMode(false)
    }
    const newConvo: Conversation = {
      id: generateId(),
      title: 'New Chat',
      messages: [],
      sessionId: generateId(),
      createdAt: Date.now(),
      updatedAt: Date.now(),
    }
    setConversations((prev) => [newConvo, ...prev])
    setActiveConvoId(newConvo.id)
    setSidebarOpen(false)
    setInputValue('')
  }, [sampleMode])

  const sendMessage = useCallback(
    async (content: string) => {
      if (!content.trim() || isLoading) return

      let currentConvoId = activeConvoId
      let currentConvos = sampleMode ? [] : [...conversations]

      // If no active conversation, create one
      if (!currentConvoId || sampleMode) {
        if (sampleMode) {
          setSampleMode(false)
        }
        const newConvo: Conversation = {
          id: generateId(),
          title: content.slice(0, 50),
          messages: [],
          sessionId: generateId(),
          createdAt: Date.now(),
          updatedAt: Date.now(),
        }
        currentConvos = [newConvo, ...currentConvos]
        currentConvoId = newConvo.id
        setActiveConvoId(newConvo.id)
      }

      const userMessage: ChatMessage = {
        id: generateId(),
        role: 'user',
        content: content.trim(),
        recommendations: [],
        is_clarifying: false,
        timestamp: Date.now(),
      }

      // Add user message
      const updatedConvos = currentConvos.map((c) => {
        if (c.id === currentConvoId) {
          const updatedTitle = c.messages.length === 0 ? content.slice(0, 50) : c.title
          return {
            ...c,
            title: updatedTitle,
            messages: [...c.messages, userMessage],
            updatedAt: Date.now(),
          }
        }
        return c
      })
      setConversations(updatedConvos)
      setInputValue('')
      setIsLoading(true)
      setActiveAgentId(AGENT_ID)

      // Reset textarea height
      if (textareaRef.current) {
        textareaRef.current.style.height = 'auto'
      }

      try {
        const sessionId = updatedConvos.find((c) => c.id === currentConvoId)?.sessionId ?? generateId()
        const result = await callAIAgent(content.trim(), AGENT_ID, { session_id: sessionId })

        let assistantMessage: ChatMessage

        if (result.success) {
          const parsed = parseAgentResponse(result)
          assistantMessage = {
            id: generateId(),
            role: 'assistant',
            content: parsed.response_text,
            recommendations: parsed.recommendations,
            is_clarifying: parsed.is_clarifying,
            timestamp: Date.now(),
          }
        } else {
          assistantMessage = {
            id: generateId(),
            role: 'error',
            content: result.error ?? 'Failed to get a response. Please try again.',
            recommendations: [],
            is_clarifying: false,
            timestamp: Date.now(),
          }
        }

        setConversations((prev) =>
          prev.map((c) => {
            if (c.id === currentConvoId) {
              return {
                ...c,
                messages: [...c.messages, assistantMessage],
                updatedAt: Date.now(),
              }
            }
            return c
          })
        )
      } catch {
        setConversations((prev) =>
          prev.map((c) => {
            if (c.id === currentConvoId) {
              return {
                ...c,
                messages: [
                  ...c.messages,
                  {
                    id: generateId(),
                    role: 'error' as const,
                    content: 'Network error. Please check your connection and try again.',
                    recommendations: [],
                    is_clarifying: false,
                    timestamp: Date.now(),
                  },
                ],
                updatedAt: Date.now(),
              }
            }
            return c
          })
        )
      } finally {
        setIsLoading(false)
        setActiveAgentId(null)
      }
    },
    [activeConvoId, conversations, isLoading, sampleMode]
  )

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendMessage(inputValue)
    }
  }

  const handleTextareaChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setInputValue(e.target.value)
    // Auto-expand
    const textarea = e.target
    textarea.style.height = 'auto'
    textarea.style.height = Math.min(textarea.scrollHeight, 120) + 'px'
  }

  const deleteConversation = useCallback(
    (convoId: string) => {
      setConversations((prev) => prev.filter((c) => c.id !== convoId))
      if (activeConvoId === convoId) {
        setActiveConvoId(null)
      }
    },
    [activeConvoId]
  )

  const handleSampleToggle = (checked: boolean) => {
    setSampleMode(checked)
    if (checked) {
      setActiveConvoId(SAMPLE_CONVERSATIONS[0]?.id ?? null)
    } else {
      setActiveConvoId(conversations.length > 0 ? conversations[0]?.id ?? null : null)
    }
  }

  if (!mounted) {
    return (
      <div style={THEME_VARS} className="min-h-screen bg-background flex items-center justify-center">
        <div className="animate-pulse text-muted-foreground text-sm">Loading...</div>
      </div>
    )
  }

  return (
    <ErrorBoundary>
      <div style={THEME_VARS} className="min-h-screen bg-background text-foreground flex relative overflow-hidden">
        {/* Sidebar Overlay for mobile */}
        {sidebarOpen && (
          <div
            className="fixed inset-0 bg-black/20 z-30 md:hidden"
            onClick={() => setSidebarOpen(false)}
          />
        )}

        {/* Sidebar */}
        <aside
          className={`fixed md:relative z-40 h-screen flex flex-col border-r transition-all duration-300 ${sidebarOpen ? 'w-72 translate-x-0' : 'w-0 -translate-x-full md:w-0 md:-translate-x-full'}`}
          style={{
            backgroundColor: 'hsl(35, 25%, 90%)',
            borderColor: 'hsl(35, 20%, 85%)',
          }}
        >
          <div className={`flex flex-col h-full ${sidebarOpen ? 'opacity-100' : 'opacity-0'} transition-opacity duration-200 w-72`}>
            {/* Sidebar Header */}
            <div className="p-4 border-b flex items-center justify-between" style={{ borderColor: 'hsl(35, 20%, 85%)' }}>
              <h2 className="font-serif font-bold text-base truncate" style={{ color: 'hsl(30, 22%, 14%)' }}>
                Product Advisor
              </h2>
              <Button variant="ghost" size="icon" onClick={() => setSidebarOpen(false)} className="shrink-0">
                <IoChevronBack className="w-4 h-4" />
              </Button>
            </div>

            {/* New Chat Button */}
            <div className="p-3">
              <Button
                variant="outline"
                className="w-full gap-2 text-sm justify-start"
                onClick={createNewConversation}
              >
                <IoAdd className="w-4 h-4" />
                New Chat
              </Button>
            </div>

            {/* Conversation List */}
            <ScrollArea className="flex-1">
              <div className="px-3 pb-3 space-y-1">
                {displayConversations.length === 0 && (
                  <p className="text-xs text-muted-foreground text-center py-6">No conversations yet</p>
                )}
                {displayConversations.map((convo) => (
                  <button
                    key={convo.id}
                    onClick={() => {
                      setActiveConvoId(convo.id)
                      setSidebarOpen(false)
                    }}
                    className={`w-full text-left p-3 rounded-lg text-sm transition-colors duration-150 group flex items-start gap-2 ${activeConvoId === convo.id ? 'bg-secondary/80' : 'hover:bg-secondary/40'}`}
                  >
                    <IoChatbubbles className="w-4 h-4 mt-0.5 shrink-0 text-muted-foreground" />
                    <div className="flex-1 min-w-0">
                      <p className="truncate font-medium text-xs" style={{ color: 'hsl(30, 22%, 14%)' }}>
                        {convo.title}
                      </p>
                      <p className="text-[10px] text-muted-foreground mt-0.5">
                        {formatTimestamp(convo.updatedAt)}
                      </p>
                    </div>
                    {!sampleMode && (
                      <button
                        onClick={(e) => {
                          e.stopPropagation()
                          deleteConversation(convo.id)
                        }}
                        className="opacity-0 group-hover:opacity-100 transition-opacity p-1 rounded hover:bg-red-100"
                      >
                        <IoTrash className="w-3 h-3 text-muted-foreground hover:text-red-600" />
                      </button>
                    )}
                  </button>
                ))}
              </div>
            </ScrollArea>

            {/* Sidebar Footer - KB and Sample Toggle */}
            <div className="p-3 border-t space-y-3" style={{ borderColor: 'hsl(35, 20%, 85%)' }}>
              <Button
                variant="ghost"
                className="w-full gap-2 text-sm justify-start text-muted-foreground"
                onClick={() => setKbOpen(true)}
              >
                <IoDocument className="w-4 h-4" />
                Knowledge Base
              </Button>
              <div className="flex items-center justify-between px-2">
                <span className="text-xs text-muted-foreground">Sample Data</span>
                <Switch checked={sampleMode} onCheckedChange={handleSampleToggle} />
              </div>
            </div>
          </div>
        </aside>

        {/* Main Chat Area */}
        <main className="flex-1 flex flex-col h-screen min-w-0">
          {/* Chat Header */}
          <header className="h-14 border-b border-border/40 flex items-center px-4 gap-3 bg-background shrink-0">
            <Button variant="ghost" size="icon" onClick={() => setSidebarOpen(true)} className="shrink-0">
              <IoMenu className="w-5 h-5" />
            </Button>
            <div className="flex-1 min-w-0">
              <h1 className="font-serif font-bold text-lg truncate text-foreground">
                {activeConvo?.title ?? 'Product Advisor'}
              </h1>
            </div>
            <Button
              variant="ghost"
              size="icon"
              onClick={createNewConversation}
              title="New Chat"
              className="shrink-0"
            >
              <IoAdd className="w-5 h-5" />
            </Button>
          </header>

          {/* Messages Area */}
          <div className="flex-1 overflow-y-auto">
            {messages.length === 0 && !isLoading ? (
              <WelcomeScreen onPromptClick={(prompt) => sendMessage(prompt)} />
            ) : (
              <div className="py-4 space-y-1 max-w-3xl mx-auto w-full">
                {messages.map((msg) => (
                  <MessageBubble key={msg.id} message={msg} />
                ))}
                {isLoading && <TypingIndicator />}
                <div ref={messagesEndRef} />
              </div>
            )}
          </div>

          {/* Input Bar */}
          <div className="border-t border-border/40 bg-background p-4 shrink-0">
            <div className="max-w-3xl mx-auto">
              <div className="flex items-end gap-2 bg-card border border-border/40 rounded-xl shadow-sm p-2">
                <textarea
                  ref={textareaRef}
                  value={inputValue}
                  onChange={handleTextareaChange}
                  onKeyDown={handleKeyDown}
                  placeholder="Describe what you're looking for..."
                  disabled={isLoading || sampleMode}
                  rows={1}
                  className="flex-1 resize-none bg-transparent px-3 py-2 text-sm text-foreground placeholder:text-muted-foreground outline-none min-h-[40px] max-h-[120px] leading-relaxed"
                />
                <Button
                  size="icon"
                  onClick={() => sendMessage(inputValue)}
                  disabled={isLoading || !inputValue.trim() || sampleMode}
                  className="shrink-0 rounded-lg h-10 w-10"
                >
                  <IoSend className="w-4 h-4" />
                </Button>
              </div>
              {sampleMode && (
                <p className="text-xs text-muted-foreground text-center mt-2">
                  Disable sample data to start chatting
                </p>
              )}
            </div>
          </div>
        </main>

        {/* Agent Status Footer */}
        <div className="fixed bottom-0 right-0 z-20 p-2">
          <div className="bg-card border border-border/30 rounded-lg shadow-sm px-3 py-1.5 flex items-center gap-2 text-[10px] text-muted-foreground">
            <span
              className={`w-1.5 h-1.5 rounded-full ${activeAgentId ? 'bg-green-500 animate-pulse' : 'bg-muted-foreground/40'}`}
            />
            <span>Product Recommendation Agent</span>
            {activeAgentId && <span className="text-green-700 font-medium">Active</span>}
          </div>
        </div>

        {/* Knowledge Base Panel */}
        <KnowledgeBasePanel isOpen={kbOpen} onClose={() => setKbOpen(false)} />
      </div>
    </ErrorBoundary>
  )
}
