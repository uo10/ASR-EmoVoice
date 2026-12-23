import {
  same,
  type Command,
  type Scope,
  type Status,
  type Update,
  type Packet,
} from '../shared/contracts'
import type { VoiceService } from './service'
import type { ConversationDB } from './library'

type Phase = 'recording' | 'transcribing' | 'review' | 'waiting' | 'synthesizing' | 'playing'
export class VoiceController {
  status: Status = 'loading'
  private active?: Scope
  private phase?: Phase
  private timer?: NodeJS.Timeout
  private turnUserMsgId?: number
  constructor(
    private db: ConversationDB,
    private service: VoiceService,
    private notify: (u: Update) => void,
  ) {
    this.start()
  }
  private start() {
    this.service.start({
      packet: this.receive,
      status: (data) => {
        this.status = data
        this.notify({ type: 'status', data })
        if (data === 'offline' && this.active) this.fail('语音服务已断开，请检查 Python 环境后重试')
      },
    })
  }
  private enter(phase: Phase) {
    this.phase = phase
    clearTimeout(this.timer)
    // Review is human-paced. Keep at most one recording until submit or discard.
    if (phase === 'review') return
    this.timer = setTimeout(
      () => {
        this.fail('本次语音操作超时，请重试')
        this.service.dispose()
        this.start()
      },
      phase === 'recording' ? 300000 : 180000,
    )
  }
  private clear() {
    clearTimeout(this.timer)
    this.phase = undefined
    this.active = undefined
    this.turnUserMsgId = undefined
  }
  cancel() {
    const scope = this.active
    this.clear()
    if (scope && this.status !== 'offline') this.service.send({ ...scope, action: 'cancel' })
  }
  private fail(message: string) {
    const scope = this.active
    this.cancel()
    if (scope) this.notify({ type: 'packet', data: ['error', message, scope] })
  }
  private save(role: 'user' | 'assistant', content: string) {
    const id = this.db.append({ role, content })
    this.notify({ type: 'library', data: this.db.snapshot() })
    return id
  }
  run(cmd: Command) {
    if (this.db.active !== cmd.session_id) throw Error('Inactive session')
    if (cmd.action === 'record' || cmd.action === 'upload') {
      this.cancel()
      this.active = { session_id: cmd.session_id, request_id: cmd.request_id }
      this.enter(cmd.action === 'record' ? 'recording' : 'transcribing')
    } else if (!same(this.active, cmd)) return
    else if (cmd.action === 'cancel') {
      this.cancel()
      return
    } else if (cmd.action === 'stop' && this.phase === 'recording') this.enter('transcribing')
    else if (cmd.action === 'reply' && this.phase === 'review') {
      const history = this.db.history()
      this.turnUserMsgId = this.save('user', cmd.text)
      this.enter('waiting')
      this.service.send({ ...cmd, history })
      return
    } else return
    this.service.send(cmd)
  }
  private receive = (packet: Packet) => {
    const [kind, data, scope] = packet
    if (!scope || !same(this.active, scope)) return
    if (kind === 'review' && this.phase === 'transcribing') this.enter('review')
    else if (kind === 'analysis' && this.phase === 'waiting') {
      if (this.turnUserMsgId !== undefined) {
        try {
          this.db.setAnalysis(this.turnUserMsgId, data)
          this.notify({ type: 'library', data: this.db.snapshot() })
        } catch {
          // Keep live analysis even if persisting metadata fails.
        }
      }
    } else if (kind === 'reply' && this.phase === 'waiting') {
      try {
        this.save('assistant', data.content)
      } catch {
        this.fail('无法保存回复，请检查本地存储')
        return
      }
      this.enter('synthesizing')
    } else if (kind === 'playback_started' && this.phase === 'synthesizing') this.enter('playing')
    else if (kind === 'done' && this.phase !== 'synthesizing' && this.phase !== 'playing') {
      this.fail('语音任务提前结束，请重试')
      return
    } else if (kind === 'done' || kind === 'error') this.clear()
    else if (!['partial', 'analysis', 'spectrum', 'playback_failed'].includes(kind)) return
    this.notify({ type: 'packet', data: packet })
  }
  dispose() {
    this.cancel()
    this.db.close()
    return this.service.dispose()
  }
}
