import { create } from 'zustand'
import { useActorRef, useSelector } from '@xstate/react'
import { useEffect, useRef } from 'react'
import { voiceMachine } from './machine'
import { same, type Library, type EmotionAnalysis, type Status } from '../../shared/contracts'

interface State {
  library: Library
  status: Status
  play: boolean
  analysis?: EmotionAnalysis
  switching: boolean
  failure: string
}
export const useApp = create<State>(() => ({
  library: { sessions: [], active: '', messages: [] },
  status: 'loading',
  play: localStorage.getItem('autoplay') !== 'off',
  switching: true,
  failure: '',
}))
export function togglePlay() {
  const play = !useApp.getState().play
  localStorage.setItem('autoplay', play ? 'on' : 'off')
  useApp.setState({ play })
}
const machine = voiceMachine.provide({
  actions: {
    dispatch: ({ self }, cmd) => {
      window.voice
        .send(cmd)
        .catch(() =>
          self.send({ type: 'ERROR', scope: cmd, text: '操作失败，请检查语音服务和本地存储' }),
        )
    },
  },
})
export function useVoice() {
  const actor = useActorRef(machine)
  const state = useSelector(actor, (s) => s)
  const bins = useRef<number[]>([])
  const generation = useRef(0)
  const send = actor.send
  async function open(id?: string | null) {
    const key = ++generation.current
    send({ type: 'CANCEL' })
    bins.current = []
    useApp.setState({ switching: true, analysis: undefined, failure: '' })
    try {
      const { status, ...library } = await window.voice.open(id)
      if (key === generation.current) useApp.setState({ library, status, switching: false })
    } catch {
      if (key === generation.current)
        useApp.setState({ switching: false, failure: '无法读取会话，请重试' })
    }
  }
  useEffect(() => {
    const off = window.voice.subscribe((event) => {
      if (event.type === 'status') {
        useApp.setState({ status: event.data })
        return
      }
      if (event.type === 'library') {
        const { library, switching } = useApp.getState()
        if (!switching && event.data.active === library.active) useApp.setState({ library: event.data })
        return
      }
      const [kind, data, scope] = event.data
      if (!scope || !same(actor.getSnapshot().context.scope, scope)) return
      switch (kind) {
        case 'analysis':
          useApp.setState({ analysis: data })
          break
        case 'spectrum':
          bins.current = data
          break
        case 'partial':
          send({ type: 'PARTIAL', scope, text: data })
          break
        case 'review': {
          const text = data
            .filter((s) => s.available)
            .map((s) => s.text)
            .join('')
            .trim()
          if (!text) {
            void window.voice.send({ ...scope, action: 'cancel' }).catch(() => {})
            send({ type: 'ERROR', scope, text: '没有听清，请再说一次' })
          } else send({ type: 'REVIEW', scope, text })
          break
        }
        case 'reply':
          send({ type: 'REPLY', scope })
          break
        case 'playback_started':
          bins.current = []
          send({ type: 'PLAY', scope })
          break
        case 'playback_failed':
          send({ type: 'FAILED', scope })
          break
        case 'done':
          send({ type: 'DONE', scope })
          break
        case 'error':
          send({ type: 'ERROR', scope, text: data })
          break
      }
    })
    void open()
    return () => {
      generation.current++
      off()
    }
  }, [actor])
  function start() {
    const { switching, library } = useApp.getState()
    if (!library.active || switching) return
    bins.current = []
    useApp.setState({ analysis: undefined })
    send({ type: 'START', scope: { session_id: library.active, request_id: crypto.randomUUID() } })
  }
  function upload(path: string, name?: string) {
    const { switching, library } = useApp.getState()
    if (!library.active || switching || !path.trim()) return
    bins.current = []
    useApp.setState({ analysis: undefined })
    send({
      type: 'UPLOAD',
      scope: { session_id: library.active, request_id: crypto.randomUUID() },
      path: path.trim(),
      name,
    })
  }
  async function pickAndUpload() {
    const { switching, library } = useApp.getState()
    if (!library.active || switching || actor.getSnapshot().value !== 'idle') return
    try {
      const picked = await window.voice.pickAudio()
      if (picked && actor.getSnapshot().value === 'idle') upload(picked.path, picked.name)
    } catch {
      // Ignore canceled or unavailable dialog errors.
    }
  }
  return { state, send, open, start, upload, pickAndUpload, bins }
}
export type Voice = ReturnType<typeof useVoice>
