import { describe, it, expect, vi } from 'vitest'
import { createActor } from 'xstate'
import { randomUUID } from 'node:crypto'
import { voiceMachine } from '../../src/renderer/src/machine'
import {
  analysisSchema,
  packetSchema,
  type Command,
  type Scope,
  type Update,
} from '../../src/shared/contracts'
import { ConversationDB } from '../../src/main/library'
import { VoiceController } from '../../src/main/controller'
import type { VoiceSink } from '../../src/main/service'

const scope = { session_id: randomUUID(), request_id: randomUUID() }
const stale = { ...scope, request_id: randomUUID() }
function start() {
  const sent: Command[] = []
  const actor = createActor(
    voiceMachine.provide({
      actions: {
        dispatch: (_, cmd) => {
          sent.push(cmd)
        },
      },
    }),
  ).start()
  actor.send({ type: 'START', scope })
  return { actor, sent, mode: () => actor.getSnapshot().value }
}
describe('XState voice interaction', () => {
  it('requires a second confirmation, ignores empty text, repeated clicks and out-of-order events', () => {
    const { actor, mode, sent } = start()
    actor.send({ type: 'REVIEW', scope, text: 'too early' })
    expect(mode()).toBe('recording')
    actor.send({ type: 'STOP' })
    actor.send({ type: 'STOP' })
    actor.send({ type: 'REVIEW', scope: stale, text: 'stale' })
    expect(mode()).toBe('transcribing')
    actor.send({ type: 'REVIEW', scope, text: '原文' })
    actor.send({ type: 'EDIT', text: ' ' })
    actor.send({ type: 'SUBMIT', play: true })
    expect(mode()).toBe('review')
    actor.send({ type: 'EDIT', text: ' 修改后 ' })
    actor.send({ type: 'SUBMIT', play: true })
    actor.send({ type: 'SUBMIT', play: true })
    expect(sent).toEqual([
      { ...scope, action: 'record' },
      { ...scope, action: 'stop' },
      { ...scope, action: 'reply', play: true, text: '修改后' },
    ])
    actor.send({ type: 'PLAY', scope })
    expect(mode()).toBe('waiting')
    actor.send({ type: 'REPLY', scope })
    actor.send({ type: 'PLAY', scope })
    actor.send({ type: 'DONE', scope: stale })
    expect(mode()).toBe('playing')
    actor.send({ type: 'DONE', scope })
    expect(mode()).toBe('idle')
    actor.stop()
  })
  it('invalidates the scope after cancellation and recovers on errors', () => {
    const { actor, sent, mode } = start()
    actor.send({ type: 'CANCEL' })
    actor.send({ type: 'CANCEL' })
    actor.send({ type: 'START', scope: stale })
    actor.send({ type: 'ERROR', scope, text: 'expired' })
    expect(mode()).toBe('recording')
    actor.send({ type: 'ERROR', scope: stale, text: 'no device' })
    expect(mode()).toBe('idle')
    expect(actor.getSnapshot().context.error).toBe('no device')
    expect(sent.filter((c) => c.action === 'cancel')).toHaveLength(1)
    actor.stop()
  })
  it('supports local audio upload transitions and cancellation', () => {
    const sent: Command[] = []
    const actor = createActor(
      voiceMachine.provide({
        actions: {
          dispatch: (_, cmd) => {
            sent.push(cmd)
          },
        },
      }),
    ).start()
    actor.send({ type: 'UPLOAD', scope, path: 'C:/audio/demo.wav', name: 'demo.wav' })
    expect(actor.getSnapshot().value).toBe('transcribing')
    expect(actor.getSnapshot().context.fileName).toBe('demo.wav')
    actor.send({ type: 'PARTIAL', scope, text: '局部转写' })
    expect(actor.getSnapshot().context.hint).toBe('局部转写')
    actor.send({ type: 'REVIEW', scope, text: '完整转写' })
    expect(actor.getSnapshot().value).toBe('review')
    expect(actor.getSnapshot().context.draft).toBe('完整转写')
    actor.send({ type: 'SUBMIT', play: false })
    expect(sent).toEqual([
      { ...scope, action: 'upload', path: 'C:/audio/demo.wav' },
      { ...scope, action: 'reply', play: false, text: '完整转写' },
    ])
    actor.stop()
  })
})
it('validates scoped FFT and refuses fabricated or inconsistent emotion results', () => {
  expect(packetSchema.safeParse(['spectrum', Array(24).fill(0), scope]).success).toBe(true)
  expect(packetSchema.safeParse(['spectrum', Array(23).fill(0), scope]).success).toBe(false)
  const absent = {
    available: false,
    probabilities: null,
    label: 'uncertain',
    confidence: 0,
    quality: 0,
    latency_ms: 0,
  }
  const sample = {
    labels: 'abcdefg'.split(''),
    acoustic: absent,
    semantic: absent,
    fusion: { ...absent, acoustic_weight: 0, text_weight: 0, is_uncertain: true, conflict_score: 0 },
  }
  expect(analysisSchema.safeParse(sample).success).toBe(true)
  const scores = { ...absent, quality: 1, probabilities: [0.5, 0.5, 0, 0, 0, 0, 0], confidence: 0.5 }
  const acoustic = { ...scores, available: true, label: 'a', quality: 0.8, confidence: 0.4 }
  const fusion = { ...sample.fusion, ...scores, acoustic_weight: 1, label: 'a' }
  expect(analysisSchema.safeParse({ ...sample, acoustic, fusion }).success).toBe(true)
  expect(analysisSchema.safeParse({ ...sample, acoustic: { ...acoustic, confidence: 0.5 } }).success).toBe(false)
  for (const [available, label, valid] of [
    [false, 'a', false],
    [true, 'b', false],
    [true, 'a', true],
  ] as const)
    expect(
      analysisSchema.safeParse({ ...sample, acoustic: { ...scores, available, label } }).success,
    ).toBe(valid)
})

function fixture() {
  const db = new ConversationDB(':memory:')
  const events: Update[] = []
  let sink!: VoiceSink
  const service = {
    start: (s: VoiceSink) => {
      sink = s
    },
    send: vi.fn(),
    dispose: vi.fn(),
  }
  const controller = new VoiceController(db, service, (u) => events.push(u))
  const current: Scope = { session_id: db.active, request_id: randomUUID() }
  return { db, controller, service, events, current, sink }
}
it('isolates SQLite history, accepts a single reply and drops late packets after switching', () => {
  const { db, controller, service, current, sink } = fixture()
  try {
    for (let i = 0; i < 8; i++) db.append({ role: 'user', content: String(i) })
    controller.run({ ...current, action: 'record' })
    controller.run({ ...current, action: 'stop' })
    sink.packet(['review', [{ text: '原文', latency_ms: 10, available: true }], current])
    controller.run({ ...current, action: 'reply', text: '确认', play: true })
    expect(service.send.mock.lastCall?.[0].history.map((m: { content: string }) => m.content)).toEqual([
      '2',
      '3',
      '4',
      '5',
      '6',
      '7',
    ])
    const data = { content: '回复', confidence: null, emotion: 'uncertain', semantic_ms: 0 }
    for (let i = 0; i < 2; i++) sink.packet(['reply', data, current])
    controller.cancel()
    db.select(null)
    sink.packet(['reply', data, current])
    expect(db.history()).toEqual([])
    db.select(current.session_id)
    expect(db.snapshot().messages).toHaveLength(10)
  } finally {
    controller.dispose()
  }
})
it('persists uploaded turn analysis into SQLite and restores it in snapshot', () => {
  const { db, controller, service, current, sink } = fixture()
  try {
    controller.run({ ...current, action: 'upload', path: 'C:/sample.wav' })
    expect(service.send).toHaveBeenCalledWith({
      ...current,
      action: 'upload',
      path: 'C:/sample.wav',
    })
    sink.packet(['review', [{ text: '上传文本', latency_ms: 120, available: true }], current])
    controller.run({ ...current, action: 'reply', text: '上传文本', play: false })
    const probs = [0.6, 0.1, 0.05, 0.1, 0.05, 0.05, 0.05]
    const analysis = {
      labels: ['happy', 'sad', 'angry', 'neutral', 'surprised', 'disgusted', 'fearful'],
      acoustic: {
        label: 'happy',
        confidence: 0.6,
        probabilities: probs,
        latency_ms: 90,
        quality: 1,
        available: true,
      },
      semantic: {
        label: 'happy',
        confidence: 0.6,
        probabilities: probs,
        latency_ms: 30,
        quality: 1,
        available: true,
      },
      fusion: {
        label: 'happy',
        confidence: 0.6,
        probabilities: probs,
        acoustic_weight: 0.5,
        text_weight: 0.5,
        conflict_score: 0,
        is_uncertain: false,
      },
    }
    sink.packet(['analysis', analysis, current])
    sink.packet([
      'reply',
      { content: '收到', emotion: 'happy', confidence: 0.6, semantic_ms: 30 },
      current,
    ])
    sink.packet(['done', null, current])
    const msgs = db.snapshot().messages
    expect(msgs).toHaveLength(2)
    expect(msgs[0].role).toBe('user')
    expect(msgs[0].analysis).toEqual(analysis)
  } finally {
    controller.dispose()
  }
})
it('recovers from a lost or stalled worker and releases timers', () => {
  vi.useFakeTimers()
  const { controller, service, current, sink, events } = fixture()
  try {
    controller.run({ ...current, action: 'record' })
    sink.status('offline')
    expect(events.at(-1)).toMatchObject({ type: 'packet', data: ['error', expect.any(String), current] })
    sink.status('ready')
    controller.run({ ...current, action: 'record' })
    vi.advanceTimersByTime(300001)
    expect(service.dispose).toHaveBeenCalled()
    expect(vi.getTimerCount()).toBe(0)
  } finally {
    controller.dispose()
    vi.useRealTimers()
  }
})
