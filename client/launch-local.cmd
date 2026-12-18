@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
if /i "%~1"=="mock" set "EMOVOICE_MODE=mock"

rem Keep model overrides supplied by the caller. Resolve the repository's shared model layout.
if not defined EMOVOICE_ASR_MODEL_DIR if exist "..\models\Qwen3-ASR-0.6B\config.json" set "EMOVOICE_ASR_MODEL_DIR=%~dp0..\models\Qwen3-ASR-0.6B"
if not defined EMOVOICE_ASR_MODEL_DIR if exist "..\..\models\Qwen3-ASR-0.6B\config.json" set "EMOVOICE_ASR_MODEL_DIR=%~dp0..\..\models\Qwen3-ASR-0.6B"
if not defined EMOVOICE_VAD_DIR if exist "..\models\fsmn-vad\model.pt" set "EMOVOICE_VAD_DIR=%~dp0..\models\fsmn-vad"
if not defined EMOVOICE_VAD_DIR if exist "..\..\models\fsmn-vad\model.pt" set "EMOVOICE_VAD_DIR=%~dp0..\..\models\fsmn-vad"
if not defined EMOVOICE_TTS_MODEL_DIR if exist "..\models\kokoro-int8-multi-lang-v1_1" set "EMOVOICE_TTS_MODEL_DIR=%~dp0..\models\kokoro-int8-multi-lang-v1_1"
if not defined EMOVOICE_TEXT_EMOTION_MODEL_DIR if exist "..\models\macbert-base-emotion" set "EMOVOICE_TEXT_EMOTION_MODEL_DIR=%~dp0..\models\macbert-base-emotion"
if not defined EMOVOICE_PYTHON if exist "..\.venv\Scripts\python.exe" set "EMOVOICE_PYTHON=%~dp0..\.venv\Scripts\python.exe"

if exist "release\win-unpacked\EmoVoice.exe" (
  start "" "release\win-unpacked\EmoVoice.exe"
) else (
  call pnpm dev
)
