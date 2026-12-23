import { app, BrowserWindow, dialog, ipcMain } from 'electron'
import { basename, join, resolve } from 'node:path'
import { z } from 'zod'
import { commandSchema } from '../shared/contracts'
import { ConversationDB } from './library'
import { VoiceController } from './controller'
import { MockVoiceAdapter, PythonVoiceAdapter } from './service'

const mock = process.env.EMOVOICE_MODE === 'mock'
const devURL = !app.isPackaged && process.env.ELECTRON_RENDERER_URL
const root = app.isPackaged ? join(process.resourcesPath, 'backend') : resolve(__dirname, '../../..')
if (!app.isPackaged && process.env.EMOVOICE_TEST_DIR)
  app.setPath('userData', process.env.EMOVOICE_TEST_DIR)
if (!app.requestSingleInstanceLock()) app.quit()
else
  app.whenReady().then(() => {
    const win = new BrowserWindow({
      width: 1260,
      height: 824,
      minWidth: 800,
      minHeight: 600,
      show: false,
      title: 'EmoVoice',
      backgroundColor: '#ffffff',
      autoHideMenuBar: true,
      webPreferences: {
        preload: join(__dirname, '../preload/index.js'),
        sandbox: true,
        contextIsolation: true,
        nodeIntegration: false,
      },
    })
    win.removeMenu()
    const wc = win.webContents
    wc.setWindowOpenHandler(() => ({ action: 'deny' }))
    wc.on('will-navigate', (event) => event.preventDefault())
    wc.session.setPermissionRequestHandler((_wc, _perm, respond) => respond(false))
    const db = new ConversationDB(
      join(app.getPath('userData'), mock ? 'demo.sqlite' : 'conversations.sqlite'),
    )
    const voice = new VoiceController(
      db,
      mock ? new MockVoiceAdapter() : new PythonVoiceAdapter(root),
      (update) => {
        if (!wc.isDestroyed()) wc.send('voice:update', update)
      },
    )
    function check(event: Electron.IpcMainInvokeEvent) {
      if (event.sender !== wc || event.senderFrame !== wc.mainFrame) throw Error('Invalid sender')
    }
    ipcMain.handle('session:open', (event, value) => {
      check(event)
      const id = z.uuid().nullish().parse(value)
      voice.cancel()
      if (id !== undefined) db.select(id)
      return { ...db.snapshot(), status: voice.status }
    })
    ipcMain.handle('voice:command', (event, input) => {
      check(event)
      try {
        voice.run(commandSchema.parse(input))
      } catch {
        voice.cancel()
        throw Error('Voice command failed')
      }
    })
    ipcMain.handle('audio:pick', async (event) => {
      check(event)
      const result = await dialog.showOpenDialog(win, {
        title: '选择本地音频文件',
        properties: ['openFile'],
        filters: [
          { name: '音频文件', extensions: ['wav', 'flac', 'ogg', 'mp3', 'm4a', 'aiff'] },
          { name: '所有文件', extensions: ['*'] },
        ],
      })
      if (result.canceled || !result.filePaths[0]) return null
      return { path: result.filePaths[0], name: basename(result.filePaths[0]) }
    })
    wc.on('did-start-loading', () => voice.cancel())
    wc.on('render-process-gone', () => voice.cancel())
    win.once('ready-to-show', () => win.show())
    app.on('second-instance', () => {
      if (win.isMinimized()) win.restore()
      win.focus()
    })
    let closing = false
    const shutdown = () => {
      if (closing) return
      closing = true
      void Promise.resolve(voice.dispose()).finally(() => app.quit())
    }
    app.on('before-quit', (event) => {
      if (!closing) {
        event.preventDefault()
        shutdown()
      }
    })
    win.once('closed', shutdown)
    app.on('window-all-closed', shutdown)
    if (devURL) void win.loadURL(devURL)
    else void win.loadFile(join(__dirname, '../renderer/index.html'))
  })
