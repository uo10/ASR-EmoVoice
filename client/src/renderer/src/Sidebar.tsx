import { MessageCircle, PanelLeftClose, Plus, Settings2, ChevronRight } from 'lucide-react'
import { motion } from 'motion/react'
import { Brand } from './Art'
import { spring } from './motion'
import { useApp, type Voice } from './store'
import css from './app.module.css'

export function Sidebar({
  open,
  collapse,
  settings,
}: {
  open: Voice['open']
  collapse: () => void
  settings: () => void
}) {
  const { sessions, active } = useApp((s) => s.library)
  return (
    <motion.aside
      initial={{ opacity: 0, x: -90 }}
      animate={{ opacity: 1, x: 0 }}
      exit={{ opacity: 0, x: -90 }}
      transition={spring}
      className={css.sidebar}
    >
      <header className={css.brand}>
        <Brand />
        EmoVoice
        <button title="收起侧栏" aria-label="收起侧栏" onClick={collapse}>
          <PanelLeftClose size={19} />
        </button>
      </header>
      <button className={css.create} onClick={() => open(null)}>
        <Plus size={19} />
        新建对话<kbd>Ctrl N</kbd>
      </button>
      <h2>最近会话</h2>
      <nav aria-label="最近会话">
        {sessions.map((item) => (
          <motion.button
            layout="position"
            transition={spring}
            key={item.id}
            aria-current={item.id === active}
            title={item.title || '新对话'}
            className={css.session}
            onClick={() => {
              if (item.id !== active) void open(item.id)
            }}
          >
            <MessageCircle size={17} />
            <span>{item.title || '新对话'}</span>
            {item.id === active && <motion.i layoutId="active" transition={spring} />}
          </motion.button>
        ))}
      </nav>
      <footer>
        <button className={css.session} onClick={settings}>
          <Settings2 size={19} />
          设置
          <ChevronRight size={16} />
        </button>
      </footer>
    </motion.aside>
  )
}
