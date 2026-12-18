import { contextBridge, ipcRenderer } from 'electron'
import type { Bridge, Update } from '../shared/contracts'

const bridge: Bridge = {
  open: (id) => ipcRenderer.invoke('session:open', id),
  send: (command) => ipcRenderer.invoke('voice:command', command),
  subscribe: (fn) => {
    const listener = (_: Electron.IpcRendererEvent, value: Update) => fn(value)
    ipcRenderer.on('voice:update', listener)
    return () => {
      ipcRenderer.removeListener('voice:update', listener)
    }
  },
}
contextBridge.exposeInMainWorld('voice', bridge)
