import { useLayoutEffect, useRef, type ReactNode } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { Brand } from './Art'
import { EmotionPanel } from './EmotionPanel'
import { useApp } from './store'
import { fade, smooth } from './motion'
import css from './app.module.css'

// AnimatePresence waits for the previous list to exit before mounting this one.
function MessageList({
  history,
  latestId,
  children,
}: {
  history: boolean
  latestId: number
  children: ReactNode
}) {
  const scroller = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    const el = scroller.current!
    el.scrollTop = el.scrollHeight

    // The analysis can expand after the reply arrives. Respect manual scrolling.
    let pinned = true
    const onScroll = () => {
      pinned = el.scrollHeight - el.scrollTop - el.clientHeight <= 2
    }
    const observer = new ResizeObserver(() => {
      if (pinned) el.scrollTop = el.scrollHeight
    })
    observer.observe(el)
    for (const item of Array.from(el.children).slice(-2)) observer.observe(item)
    el.addEventListener('scroll', onScroll)
    return () => {
      observer.disconnect()
      el.removeEventListener('scroll', onScroll)
    }
  }, [latestId])

  return (
    <motion.div
      ref={scroller}
      className={history ? css.history : css.stream}
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={fade}
    >
      {children}
    </motion.div>
  )
}

export function Stream({ review, history }: { review: boolean; history: boolean }) {
  const { messages, active } = useApp((s) => s.library)
  const liveAnalysis = useApp((s) => s.analysis)
  const visible = history ? messages : messages.slice(-2)
  const lastUserId = [...visible].reverse().find((m) => m.role === 'user')?.id
  const empty = messages.length === 0

  return (
    <section
      className={css.viewport}
      aria-live="polite"
      data-review={review}
      data-empty={empty}
    >
      <AnimatePresence mode="wait" initial={false}>
        {empty ? (
          <motion.div
            className={css.empty}
            key="empty"
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -12 }}
            transition={smooth}
          >
            <h1>时刻准备</h1>
          </motion.div>
        ) : (
          <MessageList
            key={active + ':' + String(history)}
            history={history}
            latestId={messages[messages.length - 1].id}
          >
            {visible.map((message) => {
              const isLastUser = message.role === 'user' && message.id === lastUserId
              const analysis = message.analysis ?? (isLastUser ? liveAnalysis : undefined)
              return (
                <motion.div
                  key={message.id}
                  className={css.turnItem}
                  data-role={message.role}
                  initial={{ opacity: 0, y: 12 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={smooth}
                >
                  <article data-role={message.role}>
                    {message.role === 'assistant' && (
                      <span className={css.replyMark} aria-hidden>
                        <Brand size={18} />
                      </span>
                    )}
                    <div className={css.msgText}>{message.content}</div>
                  </article>
                  {message.role === 'user' && (
                    <AnimatePresence initial={false}>
                      {analysis && (
                        <EmotionPanel
                          key={`emo-${message.id}`}
                          analysis={analysis}
                          defaultOpen={!history || isLastUser}
                        />
                      )}
                    </AnimatePresence>
                  )}
                </motion.div>
              )
            })}
          </MessageList>
        )}
      </AnimatePresence>
    </section>
  )
}
