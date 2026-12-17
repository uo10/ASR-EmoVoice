import { AnimatePresence, motion } from 'motion/react'
import { useApp } from './store'
import { soft, fade, spring } from './motion'
import css from './app.module.css'

export function Stream({ review, history }: { review: boolean; history: boolean }) {
  const { messages, active } = useApp((s) => s.library)
  return (
    <motion.section
      className={css.viewport}
      aria-live="polite"
      animate={{ bottom: review ? 'calc(7.2vh + 258px)' : 'calc(7.2vh + 124px)' }}
      transition={spring}
    >
      <AnimatePresence mode="wait" initial={false}>
        {messages.length === 0 ? (
          <motion.div
            className={css.empty}
            key="empty"
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            transition={soft}
          >
            <h1>时刻准备</h1>
          </motion.div>
        ) : (
          <motion.div
            key={active + history}
            className={history ? css.history : css.stream}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={fade}
          >
            <AnimatePresence initial={false} mode="popLayout">
              {(history ? messages : messages.slice(-2)).map((message) => (
                <motion.article
                  key={message.id}
                  data-role={message.role}
                  layout="position"
                  initial={{ opacity: 0, y: 36 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -48 }}
                  transition={{ ...soft, opacity: fade }}
                >
                  <small>{message.role === 'user' ? '我' : 'EmoVoice'}</small>
                  <div>{message.content}</div>
                </motion.article>
              ))}
            </AnimatePresence>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.section>
  )
}
