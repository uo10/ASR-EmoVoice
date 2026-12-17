# EmoVoice 桌面端

客户端位于 ASR-EmoVoice 的 `client/`。主进程通过标准输入输出连接一个常驻 Python Worker。程序无需另外启动 HTTP 服务。开发环境使用 electron-vite 的本机热更新服务器。

## 从现有工作区启动

Windows 可双击 `launch-local.cmd`。它优先运行已构建的 `release/win-unpacked/EmoVoice.exe`，从仓库及其上一级的 models 目录查找模型，保留已有环境变量。传入 `mock` 可演示交互。没有打包产物时脚本会调用 `pnpm dev`，需先安装前端依赖。修改代码后请直接使用开发命令，或重新打包。

使用 Node.js 24 与 pnpm 11。在本目录运行以下命令。

```powershell
pnpm install --frozen-lockfile
pnpm dev
```

无设备或无模型时，可在新的 PowerShell 窗口运行以下命令。切换模式前退出当前应用，避免单实例锁唤回旧窗口。

```powershell
$env:EMOVOICE_MODE = 'mock'
pnpm dev
```

Mock 使用固定转写样本、演示回复及合成频谱，不采集、不发声，也不运行 Python。将 `EMOVOICE_MODE` 改回 `python` 即可恢复真实模式。

## Python 和模型

在仓库根目录按 [后端说明](../README.md) 配置兼容的 PyTorch、torchaudio 与 `requirements-realtime-asr.txt`。本机测试使用 Python 3.12。主进程按以下优先级寻找解释器。

1. `EMOVOICE_PYTHON` 指定的可执行文件路径。
2. 后端根目录下的 `.venv`。
3. Windows 的 `%LOCALAPPDATA%\EmoVoice\qwen-asr-venv\Scripts\python.exe`。
4. PATH 中的 `python`（Windows）或 `python3`。

模型目录可通过启动进程的环境变量配置。请使用绝对路径。开发版后端根目录为仓库，安装版为应用的 `resources/backend`。

| 变量 | 相对后端根目录的默认位置 | 用途 |
| --- | --- | --- |
| EMOVOICE_ASR_MODEL_DIR | models/Qwen3-ASR-0.6B | 本地转写 |
| EMOVOICE_VAD_DIR | models/fsmn-vad | 分段检测 |
| EMOVOICE_TEXT_EMOTION_MODEL_DIR | models/macbert-base-emotion | 可选的单句七分类检查点，需包含训练权重 |
| EMOVOICE_TTS_MODEL_DIR | models/kokoro-int8-multi-lang-v1_1 | Kokoro INT8 中文合成 |
| EMOVOICE_TTS_SPEAKER_ID | 3 | 说话人编号 |

ASR 和 VAD 还会查找上一级的同名模型目录。未配置完整的 `LLM_BASE_URL`、`LLM_MODEL`、`LLM_API_KEY` 时使用仓库现有规则回复。启用在线服务会将已确认文本、最近最多六条历史和语气提示发给配置的服务。凭据由 Python 从环境读取，客户端不会自行加载 .env，也不会向渲染器暴露凭据。合成或输出设备失败时保留文字回复。

## 交互与数据

- 点击麦克风或按空格开始，再点击对勾或按空格结束。可核对和编辑最终转写，按 Enter 发送，Shift+Enter 换行。Esc 取消当前操作或停止播报。Ctrl+N 新建对话。每个数据库复用一个未发送的空白草稿。
- 默认只显示最近两条消息。有更早的内容时可用右上角历史按钮展开全文。扬声器开关控制后续提交的自动播报。
- SQLite 由主进程通过 `node:sqlite` 操作，位于 Electron 的 `userData`。正式会话保存在 `conversations.sqlite`，模拟会话保存在 `demo.sqlite`。数据库不加密，仅记录会话与确认后的文字。自动播报偏好在本机 localStorage 中。未提交的转写和原始音频不会写进数据库。
- 点击发送后先保存用户文本，取消后续回复不会撤回已确认消息。切换会话会终止未完成操作。预览期间只保留一份内存录音，提交后按轮次消费，取消或退出时释放。TTS 临时 WAV 由原播放逻辑在结束时移除。
- 单次录音限时 5 分钟。识别、等待回复、合成、播放各限时 3 分钟。超时会清理本轮并重启服务。人工校对不限时。模型推理或远程调用进入阻塞后可能需要等当前调用返回，期间撤销的事件会被丢弃。

## 模块与协议

| 模块 | 职责 |
| --- | --- |
| src/main/service.ts | VoiceService、PythonVoiceAdapter、MockVoiceAdapter，NDJSON 分帧、进程及定时器 |
| src/main/controller.ts、library.ts | 校验轮次与阶段，生成会话历史，读写 SQLite |
| src/preload/index.ts | 仅开放 open、send、subscribe，隔离 Node 和 IPC |
| src/shared/contracts.ts | Zod 校验命令、响应、24 个 FFT 频点、ASR 分段与情绪数据 |
| src/renderer/src/machine.ts、store.ts | XState v5 交互状态机与 Zustand，频谱走独立引用，避免每一帧重绘整个 React 树 |
| src/renderer/src | Sidebar、Stream、Capsule、Wave 和可调整的动效参数与 CSS 变量 |

状态依次为 `idle → recording → transcribing → review → waiting → synthesizing → playing → idle`。中间两个等待阶段保持圆形按钮，可以主动取消。只有收到 `playback_started` 才进入播报，关闭自动播报时收到 `done` 即返回待机。

旧版 `[action, payload]` 和双元素事件保持兼容。桌面版为一轮中的每条命令附带相同的 `session_id` 和 `request_id`。例如下面的简化示例中，主进程实际使用 UUID。命令按阶段逐行发送。

```jsonl
["record",{"session_id":"S","request_id":"R"}]
["stop",{"session_id":"S","request_id":"R"}]
["reply",{"session_id":"S","request_id":"R","text":"校对后的文本","history":[],"play":true}]
```

- `stop` 在录音阶段结束采集并刷新 VAD，收到 `review` 后才允许发送。`cancel` 携带同一对标识即可丢弃该轮。播报时可用 `cancel` 中止。旧调用方仍可使用 `stop`。
- 作用于指定轮次的事件采用 `[kind, data, {session_id, request_id}]`。预热事件保留两个元素。录音阶段产生 `spectrum`、`partial` 和最终 `review`，后续产生 `analysis`、`reply`、可选的 `playback_started` 与 `spectrum`、`done`。失败由 `error` 或 `playback_failed` 表示。
- Worker 用上述标识一次性取回原始 16 kHz 单声道 AudioSample，与已校对文本共同进入处理。声学分支沿用 `acoustic.traditional_ser.predict_acoustic`。该实现目前抛出 NotImplementedError，按既有 unavailable 契约降级。标签顺序来自 `core.schemas.DATASET_LABELS`。分析结果经 `analysisSchema` 进入 Zustand 的 `analysis`，无需在 UI 层判断模型实现。

## 验证与交付

```powershell
pnpm test
pnpm build
pnpm start
pnpm e2e
$env:EMOVOICE_LIVE_TEST = '1'
pnpm e2e
pnpm dist
```

`pnpm start` 预览构建，退出后再跑其他命令。Playwright 使用隔离目录及 Electron 自带的 Chromium。默认执行 Mock 闭环，启用 LIVE_TEST 后还会验证真实 Python 模型预热。另可在仓库根目录运行以下测试。

```powershell
python -m pytest tests -q
python client/tests/live_voice.py models/kokoro-preview.wav
```

后一项需要自备语音样本、真实 VAD、ASR 与 Kokoro 模型，替代设备输入输出，禁用在线 LLM 并验证事件顺序与双向频谱。物理设备请在允许访问麦克风的系统环境下验证。

electron-builder 的产物位于 `release/`。Windows 使用 NSIS，macOS 和 Linux 分别配置 DMG 和 AppImage。仅打入应用、后端源码、依赖清单和许可证，Python 解释器、依赖、模型和密钥需在目标机单独配置。未配置签名证书时安装包没有代码签名。
