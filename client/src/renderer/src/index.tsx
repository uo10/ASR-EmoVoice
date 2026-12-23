import { useEffect, useRef, useState, type DragEvent } from 'react'
import { createRoot } from 'react-dom/client'
import { AnimatePresence, motion, MotionConfig } from 'motion/react'
import {
  History,
  PanelLeftOpen,
  SlidersHorizontal,
  Upload,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react'
import { Sidebar } from './Sidebar'
import { Stream } from './Stream'
import { Capsule } from './Capsule'
import {
  hasVisibleAnalysis,
  toggleDisplay,
  togglePlay,
  useApp,
  useVoice,
  type DisplayPrefs,
} from './store'
import { appear, quick, smooth } from './motion'
import css from './app.module.css'

const labels = {
  mock: '模拟模式',
  loading: '正在加载语音模型',
  ready: '语音就绪',
  unavailable: '语音模型未就绪',
  offline: '语音服务已断开',
}

const DISPLAY_ITEMS: { key: keyof DisplayPrefs; label: string }[] = [
  { key: 'probabilities', label: '七类情绪概率' },
  { key: 'branches', label: '声学与语义结果' },
  { key: 'weights', label: '融合权重' },
  { key: 'uncertainty', label: '不确定性与冲突' },
]

function Switch({
  label,
  checked,
  disabled = false,
  onToggle,
}: {
  label: string
  checked: boolean
  disabled?: boolean
  onToggle: () => void
}) {
  return (
    <button
      type="button"
      className={css.toggle}
      role="switch"
      aria-label={label}
      aria-checked={checked}
      disabled={disabled}
      onClick={onToggle}
    >
      <i />
    </button>
  )
}

function DisplayMenu() {
  const display = useApp((s) => s.display)
  return (
    <motion.div
      className={css.popover}
      role="dialog"
      aria-label="分析显示选项"
      initial={{ opacity: 0, y: -6, scale: 0.97 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      exit={{ opacity: 0, y: -4, scale: 0.97 }}
      transition={quick}
    >
      <div className={css.popoverRow}>
        <strong>情绪分析面板</strong>
        <Switch
          label="情绪分析面板"
          checked={display.analysis}
          onToggle={() => toggleDisplay('analysis')}
        />
      </div>
      <hr />
      {DISPLAY_ITEMS.map(({ key, label }) => (
        <div key={key} className={css.popoverRow} data-dim={!display.analysis}>
          <span>{label}</span>
          <Switch
            label={label}
            disabled={!display.analysis}
            checked={display.analysis && display[key]}
            onToggle={() => toggleDisplay(key)}
          />
        </div>
      ))}
    </motion.div>
  )
}

function Settings({ close }: { close: () => void }) {
  const ref = useRef<HTMLDialogElement>(null)
  const { status, play, display } = useApp()
  useEffect(() => {
    const el = ref.current!
    el.showModal()
    return () => el.close()
  }, [])
  return (
    <motion.dialog
      {...appear}
      ref={ref}
      className={css.settings}
      onCancel={(e) => {
        e.preventDefault()
        close()
      }}
      onClick={(e) => {
        if (e.target === ref.current) close()
      }}
      aria-labelledby="settings-title"
    >
      <section>
        <header>
          <strong id="settings-title">设置</strong>
          <button onClick={close} aria-label="关闭设置">
            <X size={20} />
          </button>
        </header>
        <div>
          自动播报回复
          <Switch label="自动播报回复" checked={play} onToggle={togglePlay} />
        </div>
        <div>
          语音服务<span>{labels[status]}</span>
        </div>
        <hr />
        <div>
          情绪分析面板
          <Switch
            label="情绪分析面板"
            checked={display.analysis}
            onToggle={() => toggleDisplay('analysis')}
          />
        </div>
        {DISPLAY_ITEMS.map(({ key, label }) => (
          <div key={key} data-dim={!display.analysis}>
            {label}
            <Switch
              label={label}
              disabled={!display.analysis}
              checked={display.analysis && display[key]}
              onToggle={() => toggleDisplay(key)}
            />
          </div>
        ))}
        <hr />
        <div>
          开始或结束录音<kbd>Space</kbd>
        </div>
        <div>
          确认发送<kbd>Enter</kbd>
        </div>
        <div>
          取消或停止播报<kbd>Esc</kbd>
        </div>
        <div>
          新建对话<kbd>Ctrl N</kbd>
        </div>
      </section>
    </motion.dialog>
  )
}

function App() {
  const voice = useVoice()
  const { library, play, status, failure, display, switching } = useApp()
  const [panel, setPanel] = useState(true)
  const [settings, setSettings] = useState(false)
  const [displayMenu, setDisplayMenu] = useState(false)
  const [history, setHistory] = useState(false)
  const [dragging, setDragging] = useState(false)
  const dragDepth = useRef(0)
  const menuWrap = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!displayMenu) return
    const onDown = (e: MouseEvent) => {
      if (!menuWrap.current?.contains(e.target as Node)) setDisplayMenu(false)
    }
    window.addEventListener('mousedown', onDown)
    return () => window.removeEventListener('mousedown', onDown)
  }, [displayMenu])

  const open = (id?: string | null) => {
    setHistory(false)
    return voice.open(id)
  }
  const { state, send } = voice

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (settings || e.repeat || e.isComposing) return
      if (e.key === 'Escape') {
        if (displayMenu) {
          setDisplayMenu(false)
          return
        }
        if (state.value === 'idle') setHistory(false)
        send({ type: 'CANCEL' })
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'n') {
        e.preventDefault()
        void open(null)
      } else if (
        state.value === 'review' &&
        e.key === 'Enter' &&
        !e.shiftKey &&
        !(e.target instanceof HTMLButtonElement)
      ) {
        e.preventDefault()
        send({ type: 'SUBMIT', play })
      } else if (
        e.code === 'Space' &&
        !(e.target instanceof HTMLTextAreaElement) &&
        !(e.target instanceof HTMLButtonElement && e.target.matches(':focus-visible'))
      ) {
        e.preventDefault()
        if (state.value === 'idle') voice.start()
        else if (state.value === 'recording') send({ type: 'STOP' })
      }
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  })

  useEffect(() => {
    if (state.value !== 'idle') setHistory(false)
  }, [state.value])

  const onDragEnter = (e: DragEvent) => {
    if (state.value !== 'idle' || !e.dataTransfer.types.includes('Files')) return
    e.preventDefault()
    dragDepth.current++
    setDragging(true)
  }
  const onDragOver = (e: DragEvent) => {
    if (state.value !== 'idle' || !e.dataTransfer.types.includes('Files')) return
    e.preventDefault()
    e.dataTransfer.dropEffect = 'copy'
  }
  const onDragLeave = (e: DragEvent) => {
    if (!dragging) return
    e.preventDefault()
    dragDepth.current = Math.max(0, dragDepth.current - 1)
    if (dragDepth.current === 0) setDragging(false)
  }
  const onDrop = (e: DragEvent) => {
    e.preventDefault()
    dragDepth.current = 0
    setDragging(false)
    if (state.value !== 'idle') return
    const file = e.dataTransfer.files?.[0]
    if (!file) return
    const filePath = window.voice.getFilePath(file)
    if (filePath) voice.upload(filePath, file.name)
  }

  const analysisActive = hasVisibleAnalysis(display)
  const canUpload = state.value === 'idle' && !switching

  return (
    <MotionConfig reducedMotion="user" transition={smooth}>
      <AnimatePresence initial={false}>
        {panel ? (
          <Sidebar open={open} collapse={() => setPanel(false)} settings={() => setSettings(true)} />
        ) : (
          <motion.button
            initial={{ opacity: 0, scale: 0.92 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.92 }}
            transition={quick}
            key="show"
            className={css.show}
            aria-label="展开侧栏"
            onClick={() => setPanel(true)}
          >
            <PanelLeftOpen size={20} />
          </motion.button>
        )}
      </AnimatePresence>
      <main
        data-panel={panel}
        onDragEnter={onDragEnter}
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        onDrop={onDrop}
      >
        <header className={css.topbar} data-panel={panel}>
          <button
            type="button"
            className={css.uploadTop}
            aria-label="上传音频"
            title="上传本地音频"
            disabled={!canUpload}
            onClick={() => void voice.pickAndUpload()}
          >
            <Upload size={15} />
            <span>上传音频</span>
          </button>

          <div className={css.toolbar}>
            {library.messages.length > 2 && state.value === 'idle' && (
              <button
                aria-label={history ? '返回聚焦' : '全部消息'}
                title={history ? '返回聚焦' : '全部消息'}
                data-active={history}
                onClick={() => setHistory(!history)}
              >
                {history ? <X size={18} /> : <History size={18} />}
              </button>
            )}
            <div ref={menuWrap} className={css.toolWrap}>
              <button
                aria-label="分析显示选项"
                title="分析显示选项"
                aria-expanded={displayMenu}
                data-active={displayMenu || analysisActive}
                onClick={() => setDisplayMenu((v) => !v)}
              >
                <SlidersHorizontal size={17} />
              </button>
              <AnimatePresence>{displayMenu && <DisplayMenu />}</AnimatePresence>
            </div>
            <span className={css.statusBadge} data-status={status}>
              <i />
              {labels[status]}
            </span>
            <button
              title={play ? '关闭自动播报' : '开启自动播报'}
              aria-label={play ? '关闭自动播报' : '开启自动播报'}
              onClick={togglePlay}
            >
              {play ? <Volume2 size={19} /> : <VolumeX size={19} />}
            </button>
          </div>
        </header>

        {failure && (
          <button className={css.retry} onClick={() => open()}>
            {failure}
          </button>
        )}
        <Stream review={state.value === 'review'} history={history} />
        <Capsule voice={voice} />
        <AnimatePresence>
          {dragging && (
            <motion.div
              className={css.dropOverlay}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={quick}
            >
              <motion.div
                className={css.dropPill}
                initial={{ scale: 0.95, y: 6 }}
                animate={{ scale: 1, y: 0 }}
                exit={{ scale: 0.95, y: 6 }}
                transition={quick}
              >
                <Upload size={17} />
                松开以上传音频
              </motion.div>
            </motion.div>
          )}
        </AnimatePresence>
      </main>
      <AnimatePresence>{settings && <Settings close={() => setSettings(false)} />}</AnimatePresence>
    </MotionConfig>
  )
}
createRoot(document.getElementById('root')!).render(<App />)
