import { AnimatePresence, motion } from 'motion/react'
import { ArrowUp, Check, FileAudio, LoaderCircle, Mic, Square, X } from 'lucide-react'
import { useLayoutEffect, useRef, useState } from 'react'
import { type Voice, useApp } from './store'
import { ease, layer, quick, smooth } from './motion'
import { Wave } from './Wave'
import css from './app.module.css'

export function Capsule({ voice }: { voice: Voice }) {
  const { state, send, start, bins } = voice
  const {
    value: mode,
    context: { draft, hint, error, fileName },
  } = state
  const play = useApp((s) => s.play)
  const switching = useApp((s) => s.switching)
  const busy = mode === 'waiting' || mode === 'synthesizing'
  const small = mode === 'idle' || busy
  const playing = mode === 'playing'
  const review = mode === 'review'
  const area = useRef<HTMLTextAreaElement>(null)
  const [height, resize] = useState(42)

  useLayoutEffect(() => {
    const el = area.current
    if (!review) {
      resize(42)
      return
    }
    if (!el) return
    el.style.height = '0px'
    const lineHeight = parseFloat(getComputedStyle(el).lineHeight) || 26
    const fitted = Math.max(42, Math.min(Math.ceil(lineHeight * 4), el.scrollHeight))
    el.style.height = fitted + 'px'
    resize(fitted)
  }, [draft, review])

  const cancel = () => send({ type: 'CANCEL' })
  const caption = {
    idle: '',
    recording: hint || '正在聆听…',
    transcribing: hint || (fileName ? `正在识别 ${fileName}…` : '正在识别…'),
    review: '',
    waiting: '正在分析与思考…',
    synthesizing: '正在合成语音…',
    playing: '正在播报',
  }[mode]

  const reviewExtra = fileName ? 96 : 70
  const targetWidth = small ? 68 : review ? 472 : playing ? 308 : 416
  const targetHeight = review ? height + reviewExtra : 68
  const targetRadius = review ? 22 : 34

  return (
    <div className={css.dock} data-state={mode}>
      <motion.div
        className={css.capsule}
        data-mode={mode}
        data-playing={playing}
        initial={false}
        animate={{
          width: targetWidth,
          height: targetHeight,
          borderRadius: targetRadius,
        }}
        transition={smooth}
      >
        <AnimatePresence initial={false}>
          {small ? (
            <motion.button
              {...layer}
              key="mic"
              disabled={switching}
              className={css.mic}
              aria-label={busy ? '取消回复' : '开始录音'}
              onClick={busy ? cancel : start}
            >
              {busy ? <LoaderCircle size={27} className={css.spin} /> : <Mic size={29} />}
            </motion.button>
          ) : review ? (
            <motion.div {...layer} key="review" className={css.composer}>
              {fileName && (
                <div className={css.fileTag}>
                  <FileAudio size={13} />
                  <span>{fileName}</span>
                </div>
              )}
              <textarea
                autoFocus
                aria-label="转写内容"
                maxLength={16000}
                className={css.draft}
                ref={area}
                value={draft}
                onChange={(e) => send({ type: 'EDIT', text: e.target.value })}
              />
              <div className={css.composerBar}>
                <button
                  type="button"
                  className={css.round}
                  aria-label="取消"
                  onClick={cancel}
                >
                  <X size={18} />
                </button>
                <button
                  type="button"
                  className={css.sendBtn}
                  aria-label="确认发送"
                  disabled={!draft.trim() || draft.length > 16000}
                  onClick={() => send({ type: 'SUBMIT', play })}
                >
                  <ArrowUp size={19} />
                </button>
              </div>
            </motion.div>
          ) : (
            <motion.div {...layer} className={css.row} key="controls">
              <div className={css.visual}>
                <Wave mode={mode} bins={bins} />
              </div>
              <button
                type="button"
                className={css.round}
                aria-label={playing ? '停止播报' : '取消'}
                onClick={cancel}
              >
                {playing ? <Square size={15} fill="currentColor" /> : <X size={19} />}
              </button>
              <AnimatePresence initial={false}>
                {mode === 'recording' && (
                  <motion.div
                    key="confirm-wrap"
                    className={css.confirmWrap}
                    initial={{ width: 0, opacity: 0, marginLeft: 0 }}
                    animate={{ width: 38, opacity: 1, marginLeft: 6 }}
                    exit={{ width: 0, opacity: 0, marginLeft: 0 }}
                    transition={{ duration: 0.22, ease }}
                  >
                    <button
                      type="button"
                      className={css.sendBtn}
                      aria-label="结束录音"
                      onClick={() => send({ type: 'STOP' })}
                    >
                      <Check size={19} />
                    </button>
                  </motion.div>
                )}
              </AnimatePresence>
            </motion.div>
          )}
        </AnimatePresence>
      </motion.div>

      <div className={css.captionSlot}>
        <AnimatePresence mode="wait" initial={false}>
          {(error || caption) && (
            <motion.div
              key={error || mode}
              initial={{ opacity: 0, y: 4 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -3 }}
              transition={quick}
              className={css.caption}
              role="status"
            >
              {error ? (
                <button className={css.error} onClick={() => send({ type: 'DISMISS' })}>
                  {error} <X size={14} />
                </button>
              ) : (
                caption
              )}
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  )
}
