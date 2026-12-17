import { AnimatePresence, motion } from 'motion/react'
import { ArrowUp, Check, Mic, Square, X, LoaderCircle } from 'lucide-react'
import { useLayoutEffect, useRef, useState } from 'react'
import { type Voice, useApp } from './store'
import { appear, spring } from './motion'
import { Wave } from './Wave'
import css from './app.module.css'

export function Capsule({ voice }: { voice: Voice }) {
  const { state, send, start, bins } = voice
  const {
    value: mode,
    context: { draft, hint, error },
  } = state
  const play = useApp((s) => s.play)
  const switching = useApp((s) => s.switching)
  const busy = mode === 'waiting' || mode === 'synthesizing'
  const small = mode === 'idle' || busy
  const playing = mode === 'playing'
  const review = mode === 'review'
  const area = useRef<HTMLTextAreaElement>(null)
  const [height, resize] = useState(40)
  useLayoutEffect(() => {
    const el = area.current
    if (!el || !review) return
    el.style.height = '0px'
    const fitted = Math.max(
      40,
      Math.min(Math.ceil(parseFloat(getComputedStyle(el).lineHeight) * 4), el.scrollHeight),
    )
    el.style.height = fitted + 'px'
    resize(fitted)
  }, [draft, review])
  const cancel = () => send({ type: 'CANCEL' })
  const caption = {
    idle: '点击麦克风，开始对话',
    recording: hint || '正在聆听…',
    transcribing: '正在识别…',
    review: '核对或编辑转写内容',
    waiting: '正在思考…',
    synthesizing: '正在合成语音…',
    playing: '正在播报',
  }[mode]
  return (
    <div className={css.dock} data-state={mode}>
      <motion.div
        className={css.capsule}
        data-playing={playing}
        initial={false}
        animate={{
          width: small ? 76 : review ? 454 : playing ? 316 : 432,
          height: review ? height + 96 : 76,
          borderRadius: review ? 30 : 38,
        }}
        transition={spring}
      >
        <AnimatePresence>
          {review && (
            <motion.textarea
              {...appear}
              key="draft"
              autoFocus
              aria-label="转写内容"
              maxLength={16000}
              className={css.draft}
              ref={area}
              value={draft}
              onChange={(e) => send({ type: 'EDIT', text: e.target.value })}
            />
          )}
        </AnimatePresence>
        <AnimatePresence initial={false} mode="popLayout">
          {small ? (
            <motion.button
              {...appear}
              key="mic"
              disabled={switching}
              className={css.mic}
              aria-label={busy ? '取消回复' : '开始录音'}
              whileHover={{ scale: 1.045, y: -2 }}
              whileTap={{ scale: 0.93 }}
              transition={spring}
              onClick={busy ? cancel : start}
            >
              {busy ? (
                <LoaderCircle size={31} className={css.spin} />
              ) : (
                <Mic size={34} />
              )}
            </motion.button>
          ) : (
            <motion.div {...appear} className={css.row} key="controls">
              <div className={css.visual}>{!review && <Wave mode={mode} bins={bins} />}</div>
              <motion.button
                layout="position"
                transition={spring}
                className={css.round}
                aria-label={playing ? '停止播报' : '取消'}
                onClick={cancel}
              >
                {playing ? <Square size={17} fill="currentColor" /> : <X size={21} />}
              </motion.button>
              <AnimatePresence>
                {(mode === 'recording' || review) && (
                  <motion.button
                    {...appear}
                    className={css.round}
                    aria-label={review ? '确认发送' : '结束录音'}
                    disabled={review && (!draft.trim() || draft.length > 16000)}
                    onClick={() => (review ? send({ type: 'SUBMIT', play }) : send({ type: 'STOP' }))}
                  >
                    {review ? <ArrowUp size={23} /> : <Check size={22} />}
                  </motion.button>
                )}
              </AnimatePresence>
            </motion.div>
          )}
        </AnimatePresence>
      </motion.div>
      <AnimatePresence mode="wait">
        <motion.div key={error || mode} {...appear} className={css.caption} role="status">
          {error ? (
            <button className={css.error} onClick={() => send({ type: 'DISMISS' })}>
              {error} <X size={14} />
            </button>
          ) : (
            caption
          )}
        </motion.div>
      </AnimatePresence>
    </div>
  )
}
