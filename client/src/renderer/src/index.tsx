import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { AnimatePresence, motion, MotionConfig } from 'motion/react'
import { History, PanelLeftOpen, Volume2, VolumeX, X } from 'lucide-react'
import { Sidebar } from './Sidebar'
import { Stream } from './Stream'
import { Capsule } from './Capsule'
import { togglePlay, useApp, useVoice } from './store'
import { spring, appear } from './motion'
import css from './app.module.css'

const labels = {
  mock: '模拟模式',
  loading: '正在加载语音模型',
  ready: '语音就绪',
  unavailable: '语音模型未就绪',
  offline: '语音服务已断开',
}
function Settings({ close }: { close: () => void }) {
  const ref = useRef<HTMLDialogElement>(null)
  const { status, play } = useApp()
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
          <button
            className={css.toggle}
            role="switch"
            aria-label="自动播报回复"
            aria-checked={play}
            onClick={togglePlay}
          >
            <i />
          </button>
        </div>
        <div>
          语音服务<span>{labels[status]}</span>
        </div>
        <p>
          {status === 'mock'
            ? '模拟模式仅演示交互，不使用麦克风或扬声器。'
            : '会话文字保存在本机。录音在本次处理结束或取消后释放。'}
        </p>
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
  const { library, play, status, failure } = useApp()
  const [panel, setPanel] = useState(true)
  const [settings, setSettings] = useState(false)
  const [history, setHistory] = useState(false)
  const open = (id?: string | null) => {
    setHistory(false)
    return voice.open(id)
  }
  const { state, send } = voice
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (settings || e.repeat || e.isComposing) return
      if (e.key === 'Escape') {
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
  return (
    <MotionConfig reducedMotion="user" transition={spring}>
      <AnimatePresence initial={false}>
        {panel ? (
          <Sidebar open={open} collapse={() => setPanel(false)} settings={() => setSettings(true)} />
        ) : (
          <motion.button
            {...appear}
            key="show"
            className={css.show}
            aria-label="展开侧栏"
            onClick={() => setPanel(true)}
          >
            <PanelLeftOpen size={21} />
          </motion.button>
        )}
      </AnimatePresence>
      <motion.main layout initial={false} data-panel={panel}>
        <div className={css.toolbar}>
          {library.messages.length > 2 && state.value === 'idle' && (
            <button
              aria-label={history ? '返回聚焦' : '全部消息'}
              title={history ? '返回聚焦' : '全部消息'}
              onClick={() => setHistory(!history)}
            >
              {history ? <X size={19} /> : <History size={19} />}
            </button>
          )}
          <span data-status={status}>
            <i />
            {labels[status]}
          </span>
          <button
            title={play ? '关闭自动播报' : '开启自动播报'}
            aria-label={play ? '关闭自动播报' : '开启自动播报'}
            onClick={togglePlay}
          >
            {play ? <Volume2 size={20} /> : <VolumeX size={20} />}
          </button>
        </div>
        {failure && (
          <button className={css.retry} onClick={() => open()}>
            {failure}
          </button>
        )}
        <Stream review={state.value === 'review'} history={history} />
        <Capsule voice={voice} />
      </motion.main>
      <AnimatePresence>{settings && <Settings close={() => setSettings(false)} />}</AnimatePresence>
    </MotionConfig>
  )
}
createRoot(document.getElementById('root')!).render(<App />)
