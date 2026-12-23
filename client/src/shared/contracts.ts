import { z } from 'zod'

export const scopeSchema = z.object({ session_id: z.uuid(), request_id: z.uuid() })
export type Scope = z.infer<typeof scopeSchema>
export const same = (a: Scope | undefined, b: Scope) =>
  a?.request_id === b.request_id && a.session_id === b.session_id
export const messageSchema = z.object({
  role: z.enum(['user', 'assistant']),
  content: z.string().min(1),
})
export type Message = z.infer<typeof messageSchema>
export const commandSchema = z.discriminatedUnion('action', [
  scopeSchema.extend({ action: z.literal('record') }),
  scopeSchema.extend({
    action: z.literal('upload'),
    path: z.string().trim().min(1),
  }),
  scopeSchema.extend({ action: z.literal('stop') }),
  scopeSchema.extend({ action: z.literal('cancel') }),
  scopeSchema.extend({
    action: z.literal('reply'),
    text: z.string().trim().min(1).max(16000),
    play: z.boolean(),
  }),
])
export type Command = z.infer<typeof commandSchema>
export type Job = Command & { history?: Message[] }
const unit = z.number().min(0).max(1)
const scores = z.object({
  label: z.string(),
  confidence: unit,
  probabilities: z.array(z.number().nonnegative()).nullable(),
})
const emotion = scores.extend({
  latency_ms: z.number().nonnegative(),
  quality: unit,
  available: z.boolean(),
})
// Order comes from core.schemas.DATASET_LABELS, never a second client label table.
export const analysisSchema = z
  .object({
    labels: z.array(z.string().min(1)).length(7),
    acoustic: emotion,
    semantic: emotion,
    fusion: scores.extend({
      acoustic_weight: unit,
      text_weight: unit,
      conflict_score: z.number().nonnegative(),
      is_uncertain: z.boolean(),
    }),
  })
  .refine(({ labels, acoustic, semantic, fusion }) => {
    if (new Set(labels).size !== 7 || labels.includes('uncertain')) return false
    return [acoustic, semantic, fusion].every((result) => {
      const p = result.probabilities
      // Rejected fusions retain their distribution for selective evaluation.
      if (p === null) {
        const absent = 'available' in result ? !result.available : result.is_uncertain
        return absent && result.label === 'uncertain' && result.confidence === 0
      }
      if ('available' in result && !result.available) return false
      if (p.length !== labels.length || Math.abs(p.reduce((a, b) => a + b, 0) - 1) > 1e-6)
        return false
      const max = Math.max(...p)
      // emotion2vec+ confidence includes the probability mass of the seven known classes.
      const confidence = result === acoustic ? max * acoustic.quality : max
      return labels[p.indexOf(max)] === result.label && Math.abs(result.confidence - confidence) <= 1e-6
    })
  })
export type EmotionAnalysis = z.infer<typeof analysisSchema>
export const statusSchema = z.enum(['loading', 'ready', 'unavailable', 'offline', 'mock'])
export type Status = z.infer<typeof statusSchema>
const stage = z.object({ stage: z.literal('asr') })
const segment = z.object({
  text: z.string(),
  latency_ms: z.number().nonnegative().default(0),
  available: z.boolean().default(true),
})
export const packetSchema = z.union([
  z.tuple([z.literal('ready'), stage]),
  z.tuple([z.literal('unavailable'), stage]),
  z.tuple([z.literal('ready'), stage, scopeSchema]),
  z.tuple([z.literal('unavailable'), stage, scopeSchema]),
  z.tuple([z.literal('partial'), z.string(), scopeSchema]),
  z.tuple([z.literal('spectrum'), z.array(unit).length(24), scopeSchema]),
  z.tuple([z.literal('review'), z.array(segment), scopeSchema]),
  z.tuple([z.literal('analysis'), analysisSchema, scopeSchema]),
  z.tuple([
    z.literal('reply'),
    z.object({
      content: z.string().trim().min(1),
      emotion: z.string(),
      confidence: unit.nullable(),
      semantic_ms: z.number().nonnegative(),
    }),
    scopeSchema,
  ]),
  z.tuple([z.literal('playback_started'), z.null(), scopeSchema]),
  z.tuple([z.literal('playback_failed'), z.null(), scopeSchema]),
  z.tuple([z.literal('done'), z.null(), scopeSchema]),
  z.tuple([z.literal('error'), z.string(), scopeSchema]),
])
export type Packet = z.infer<typeof packetSchema>
export interface StoredMessage extends Message {
  id: number
  analysis?: EmotionAnalysis
}
export interface Library {
  sessions: { id: string; title: string; updated: number }[]
  active: string
  messages: StoredMessage[]
}
export type Update =
  | { type: 'library'; data: Library }
  | { type: 'status'; data: Status }
  | { type: 'packet'; data: Packet }
export interface Bridge {
  open: (id?: string | null) => Promise<Library & { status: Status }>
  send: (command: Command) => Promise<void>
  pickAudio: () => Promise<{ path: string; name: string } | null>
  getFilePath: (file: File) => string
  subscribe: (fn: (event: Update) => void) => () => void
}
declare global {
  interface Window {
    voice: Bridge
  }
}
