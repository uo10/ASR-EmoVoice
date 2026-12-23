import { setup, assign } from 'xstate'
import type { Scope, Command } from '../../shared/contracts'
import { same } from '../../shared/contracts'

type Context = { scope?: Scope; draft: string; hint: string; error: string; fileName: string }
type Event =
  | { type: 'START'; scope: Scope }
  | { type: 'UPLOAD'; scope: Scope; path: string; name?: string }
  | { type: 'STOP' | 'CANCEL' | 'DISMISS' }
  | { type: 'EDIT'; text: string }
  | { type: 'SUBMIT'; play: boolean }
  | { type: 'REVIEW' | 'PARTIAL' | 'ERROR'; scope: Scope; text: string }
  | { type: 'REPLY' | 'PLAY' | 'FAILED' | 'DONE'; scope: Scope }

const clean: Context = { draft: '', hint: '', error: '', scope: undefined, fileName: '' }
export const voiceMachine = setup({
  types: { context: {} as Context, events: {} as Event },
  guards: { current: ({ context, event }) => 'scope' in event && same(context.scope, event.scope) },
  actions: { dispatch: (_args, _command: Command) => {}, reset: assign(() => ({ ...clean })) },
}).createMachine({
  id: 'voice',
  initial: 'idle',
  context: clean,
  on: {
    CANCEL: {
      target: '.idle',
      actions: [
        {
          type: 'dispatch',
          params: ({ context }) => ({ ...context.scope!, action: 'cancel' as const }),
        },
        'reset',
      ],
    },
    ERROR: {
      guard: 'current',
      target: '.idle',
      actions: assign(({ event }) => ({ ...clean, error: event.text })),
    },
    DISMISS: { actions: assign({ error: '' }) },
  },
  states: {
    idle: {
      on: {
        START: {
          target: 'recording',
          actions: [
            assign(({ event }) => ({ ...clean, scope: event.scope })),
            { type: 'dispatch', params: ({ event }) => ({ ...event.scope, action: 'record' as const }) },
          ],
        },
        UPLOAD: {
          target: 'transcribing',
          actions: [
            assign(({ event }) => ({ ...clean, scope: event.scope, fileName: event.name ?? '' })),
            {
              type: 'dispatch',
              params: ({ event }) => ({ ...event.scope, action: 'upload' as const, path: event.path }),
            },
          ],
        },
        CANCEL: { actions: 'reset' },
      },
    },
    recording: {
      on: {
        PARTIAL: { guard: 'current', actions: assign({ hint: ({ event }) => event.text }) },
        STOP: {
          target: 'transcribing',
          actions: {
            type: 'dispatch',
            params: ({ context }) => ({ ...context.scope!, action: 'stop' as const }),
          },
        },
      },
    },
    transcribing: {
      on: {
        PARTIAL: { guard: 'current', actions: assign({ hint: ({ event }) => event.text }) },
        REVIEW: {
          guard: 'current',
          target: 'review',
          actions: assign({ draft: ({ event }) => event.text, hint: '' }),
        },
      },
    },
    review: {
      on: {
        EDIT: { actions: assign({ draft: ({ event }) => event.text }) },
        SUBMIT: {
          guard: ({ context }) => !!context.draft.trim() && context.draft.length <= 16000,
          target: 'waiting',
          actions: {
            type: 'dispatch',
            params: ({ context, event }) => ({
              ...context.scope!,
              action: 'reply' as const,
              text: context.draft.trim(),
              play: event.play,
            }),
          },
        },
      },
    },
    waiting: { on: { REPLY: { guard: 'current', target: 'synthesizing' } } },
    synthesizing: {
      on: {
        PLAY: { guard: 'current', target: 'playing' },
        FAILED: { guard: 'current', actions: assign({ error: '语音播放失败，已保留文字回复' }) },
        DONE: {
          guard: 'current',
          target: 'idle',
          actions: assign(({ context }) => ({ ...clean, error: context.error })),
        },
      },
    },
    playing: {
      on: {
        FAILED: { guard: 'current', actions: assign({ error: '播放中断，已保留文字回复' }) },
        DONE: {
          guard: 'current',
          target: 'idle',
          actions: assign(({ context }) => ({ ...clean, error: context.error })),
        },
      },
    },
  },
})
