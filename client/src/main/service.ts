import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process'
import { existsSync } from 'node:fs'
import { join } from 'node:path'
import { createInterface } from 'node:readline'
import {
  analysisSchema,
  packetSchema,
  type EmotionAnalysis,
  type Packet,
  type Job,
  type Status,
  type Scope,
} from '../shared/contracts'

export interface VoiceSink {
  packet: (packet: Packet) => void
  status: (status: Status) => void
}
export interface VoiceService {
  start(sink: VoiceSink): void
  send(command: Job): void
  dispose(): void | Promise<void>
}

function pythonPath(root: string) {
  const relative = process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python'
  const venv = join(root, '.venv', relative)
  const local = process.env.LOCALAPPDATA
  const qwen = local && join(local, 'EmoVoice', 'qwen-asr-venv', relative)
  return (
    process.env.EMOVOICE_PYTHON ||
    (existsSync(venv)
      ? venv
      : qwen && existsSync(qwen)
        ? qwen
        : process.platform === 'win32'
          ? 'python'
          : 'python3')
  )
}

export class PythonVoiceAdapter implements VoiceService {
  private worker?: ChildProcessWithoutNullStreams
  private sink!: VoiceSink
  constructor(private root: string) {}
  start(sink: VoiceSink) {
    this.sink = sink
    if (this.worker) return
    sink.status('loading')
    const proc = spawn(pythonPath(this.root), ['-u', '-m', 'interaction.worker'], {
      cwd: this.root,
      env: { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' },
      windowsHide: true,
    })
    this.worker = proc
    const lost = () => {
      if (proc !== this.worker) return
      this.worker = undefined
      proc.kill()
      sink.status('offline')
    }
    proc.once('error', lost)
    proc.once('exit', lost)
    proc.stdin.on('error', lost)
    proc.stdout.on('error', lost)
    // Drain model diagnostics without forwarding credentials or transcripts to the renderer.
    proc.stderr.resume()
    createInterface({ input: proc.stdout, crlfDelay: Infinity }).on('line', (line) => {
      if (proc !== this.worker || !line.trim()) return
      let packet: Packet
      try {
        packet = packetSchema.parse(JSON.parse(line))
      } catch {
        lost()
        return
      }
      if (packet[0] === 'ready' || packet[0] === 'unavailable') sink.status(packet[0])
      else sink.packet(packet)
    })
  }
  send({ action, ...payload }: Job) {
    if (!this.worker && (action === 'record' || action === 'upload')) this.start(this.sink)
    if (!this.worker) throw Error('Worker offline')
    this.worker.stdin.write(JSON.stringify([action, payload]) + '\n')
  }
  async dispose() {
    const proc = this.worker
    this.worker = undefined
    if (!proc) return
    await new Promise<void>((resolve) => {
      const timeout = setTimeout(() => {
        proc.kill()
        resolve()
      }, 2500)
      proc.once('close', () => {
        clearTimeout(timeout)
        resolve()
      })
      proc.stdin.end()
    })
  }
}

const MOCK_LABELS = ['happy', 'sad', 'angry', 'neutral', 'surprised', 'disgusted', 'fearful']

function entropyConfidence(probs: number[]) {
  const h = -probs.reduce((sum, p) => (p > 0 ? sum + p * Math.log(p) : sum), 0)
  return Math.max(0, Math.min(1, 1 - h / Math.log(probs.length)))
}

function jsDivergence(a: number[], b: number[]) {
  let d = 0
  for (let i = 0; i < a.length; i++) {
    const m = 0.5 * (a[i] + b[i])
    if (a[i] > 0) d += 0.5 * a[i] * Math.log(a[i] / m)
    if (b[i] > 0) d += 0.5 * b[i] * Math.log(b[i] / m)
  }
  return Math.max(0, Math.min(Math.LN2, d))
}

function buildMockAnalysis(text: string): EmotionAnalysis {
  const conflict = /冲突|不确定|矛盾|奇怪/.test(text)
  const joyful = /开心|高兴|海边|散步|期待|太好了/.test(text)
  const acousticProbs = conflict
    ? [0.04, 0.08, 0.72, 0.06, 0.04, 0.03, 0.03]
    : joyful
      ? [0.58, 0.04, 0.03, 0.21, 0.09, 0.02, 0.03]
      : [0.12, 0.09, 0.03, 0.63, 0.06, 0.03, 0.04]
  const semanticProbs = conflict
    ? [0.68, 0.05, 0.04, 0.12, 0.06, 0.02, 0.03]
    : joyful
      ? [0.64, 0.03, 0.02, 0.19, 0.08, 0.02, 0.02]
      : [0.18, 0.07, 0.02, 0.61, 0.07, 0.02, 0.03]
  const ca = entropyConfidence(acousticProbs)
  const ct = entropyConfidence(semanticProbs)
  const eps = 1e-6
  const acousticWeight = (ca + eps) / (ca + ct + 2 * eps)
  const textWeight = 1 - acousticWeight
  const fusedProbs = acousticProbs.map((p, i) => acousticWeight * p + textWeight * semanticProbs[i])
  const argmax = (p: number[]) => {
    const m = Math.max(...p)
    return { label: MOCK_LABELS[p.indexOf(m)], max: m }
  }
  const ac = argmax(acousticProbs)
  const sm = argmax(semanticProbs)
  const fu = argmax(fusedProbs)
  const quality = conflict ? 0.91 : 0.95
  const score = jsDivergence(acousticProbs, semanticProbs)
  return analysisSchema.parse({
    labels: MOCK_LABELS,
    acoustic: {
      label: ac.label,
      confidence: ac.max * quality,
      probabilities: acousticProbs,
      latency_ms: 118,
      quality,
      available: true,
    },
    semantic: {
      label: sm.label,
      confidence: sm.max,
      probabilities: semanticProbs,
      latency_ms: 36,
      quality: 1,
      available: true,
    },
    fusion: {
      label: fu.label,
      confidence: fu.max,
      probabilities: fusedProbs,
      acoustic_weight: acousticWeight,
      text_weight: textWeight,
      conflict_score: score,
      is_uncertain: conflict,
    },
  })
}

export class MockVoiceAdapter implements VoiceService {
  private sink!: VoiceSink
  private animation?: NodeJS.Timeout
  private pending?: NodeJS.Timeout
  start(sink: VoiceSink) {
    this.sink = sink
    sink.status('mock')
  }
  private wave(scope: Scope) {
    const start = Date.now()
    this.animation = setInterval(() => {
      const t = (Date.now() - start) * 0.004
      const pulse = 0.8 + 0.12 * Math.sin(t * 2.1) + 0.08 * Math.sin(t * 4.4)
      const bins = Array.from({ length: 24 }, (_, i) => {
        const band = Math.floor(i / 2)
        const peak = Math.sin(band * 2.67 + t * 1.85 + Math.cos(t + band))
        return pulse * (0.56 + 0.36 * peak + 0.08 * Math.sin(i * 0.8 + t))
      })
      this.sink.packet(['spectrum', bins, scope])
    }, 50)
  }
  send(job: Job) {
    const { action, session_id, request_id } = job
    this.dispose()
    const scope = { session_id, request_id }
    const emit = this.sink.packet
    const transcript = '今天想放慢一点节奏，给自己留一段安静的时间。'
    if (action === 'record') {
      this.wave(scope)
      this.pending = setTimeout(() => emit(['partial', transcript.slice(0, 11), scope]), 900)
    } else if (action === 'upload') {
      this.pending = setTimeout(
        () =>
          emit([
            'review',
            [{ text: '今天天气不错，想去海边散散步。', latency_ms: 420, available: true }],
            scope,
          ]),
        520,
      )
    } else if (action === 'stop') {
      this.pending = setTimeout(
        () => emit(['review', [{ text: transcript, latency_ms: 850, available: true }], scope]),
        850,
      )
    } else if (action === 'reply') {
      const { text, play } = job
      this.pending = setTimeout(() => {
        const analysis = buildMockAnalysis(text)
        emit(['analysis', analysis, scope])
        const content =
          text === transcript
            ? '好呀。先把手边的事情放一放，泡杯茶，听听窗外的声音。'
            : '我听到了。关于「' + text + '」，你还想聊些什么？'
        emit([
          'reply',
          {
            content,
            emotion: analysis.fusion.is_uncertain ? 'uncertain' : analysis.fusion.label,
            confidence: analysis.fusion.is_uncertain ? null : analysis.fusion.confidence,
            semantic_ms: analysis.semantic.latency_ms,
          },
          scope,
        ])
        if (!play) {
          emit(['done', null, scope])
          return
        }
        this.pending = setTimeout(() => {
          emit(['playback_started', null, scope])
          this.wave(scope)
          this.pending = setTimeout(() => {
            this.dispose()
            emit(['done', null, scope])
          }, 4400)
        }, 400)
      }, 750)
    }
  }
  dispose() {
    clearTimeout(this.pending)
    clearInterval(this.animation)
  }
}
