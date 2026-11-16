# Voicebox ARM64 Linux CPU 部署记录

本文记录在本机 ARM64 Linux、无 NVIDIA GPU 环境中，从源码恢复到实际启动和 Kokoro CPU 语音生成的完整过程。目标是保留可复现的最小可行路径，不代表所有 TTS 引擎或 Tauri 桌面端都已验证。

## 1. 已验证环境

- 项目：`jamiepine/voicebox`
- 固定提交：`8af7efe62fab8d33e2a5dfbedabaa45f68a5184f`
- 系统：Linux `7.0.14`
- 架构：`aarch64` / ARM64
- Python：`3.12.13`（由 uv 安装）
- 系统 Python：`3.14.8`，未用于项目虚拟环境
- Bun：`1.4.0`
- Node.js：`v24.22.1`
- GPU：无 NVIDIA GPU；PyTorch 使用 CPU wheel
- 内存：约 62 GiB

项目目录：

```text
$VOICEBOX_WORK/github/voicebox
```

不要在不同工作目录启动后端：项目默认使用相对路径 `data`。本次后端从 `$VOICEBOX_WORK` 启动，因此实际运行数据目录是：

```text
$VOICEBOX_WORK/data
```

其中包含：

```text
$VOICEBOX_WORK/data/voicebox.db
$VOICEBOX_WORK/data/generations/
$VOICEBOX_WORK/data/profiles/
```

模型缓存目录：

```text
$HF_HOME/hub
```

## 2. 源码准备

如果源码尚未存在，先克隆仓库并切换到固定提交：

```bash
mkdir -p $VOICEBOX_WORK/github
cd $VOICEBOX_WORK/github
git clone https://github.com/jamiepine/voicebox.git
git -C voicebox checkout 8af7efe62fab8d33e2a5dfbedabaa45f68a5184f
```

本次源码目录来自 partial clone。部分 Git blob 曾缺失，不能用损坏的 tarball 覆盖工作区；恢复时按固定提交的 tree/blob 逐个校验 Git blob SHA。不要使用以下命令丢弃现有工作：

```text
git reset --hard
git clean
删除 .git
```

当前工作区仍有此前恢复过程中留下的 Tauri/资源文件变更，部署和 Web/API CPU 路径不依赖完整 Tauri 文件。启动前应先检查：

```bash
GIT_NO_LAZY_FETCH=1 git -C $VOICEBOX_WORK/github/voicebox status --short
```

## 3. JavaScript 依赖

仓库要求 Bun workspace。若依赖已经存在，直接复用；不要为 CPU 后端运行执行完整 `just setup` 或无必要地安装桌面端全量依赖。

仓库脚本：

```bash
bun run dev:web
```

本次实际使用的是 `web/node_modules/.bin/vite`。根目录没有可直接解析的 Vite binary 时，使用绝对路径启动：

```bash
cd $VOICEBOX_WORK/github/voicebox/web
node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5173
```

已验证的 Web 地址：

```text
http://127.0.0.1:5173/
```

## 4. Python 虚拟环境

使用项目自己的虚拟环境，不使用全局 `pip3`：

```bash
cd $VOICEBOX_WORK/github/voicebox
uv venv --python 3.12 backend/venv
```

如果本机已有该环境，跳过创建步骤。

### 4.1 最小后端依赖

直接安装完整 `backend/requirements.txt` 会解析 Qwen、LuxTTS、LinaCodec 等其他引擎和 Git 依赖，下载量大且不是 Kokoro CPU smoke test 所必需。本次先安装能启动 FastAPI 和基础音频链路的最小集合：

```bash
UV_HTTP_TIMEOUT=600 uv pip install \
  --python $VOICEBOX_WORK/github/voicebox/backend/venv/bin/python \
  "numpy>=1.24,<2.0" \
  "numba>=0.60,<0.61" \
  "fastapi>=0.109" \
  "uvicorn[standard]>=0.27" \
  "pydantic>=2.5" \
  "sqlalchemy>=2.0" \
  "alembic>=1.13" \
  "librosa>=0.10" \
  "soundfile>=0.12" \
  "pedalboard>=0.9,<0.9.21" \
  "httpx>=0.27" \
  "fastmcp>=3,<4" \
  "sse-starlette>=2" \
  "python-multipart>=0.0.6" \
  "Pillow>=10" \
  "huggingface_hub>=0.20"
```

`pedalboard` 必须限制在 `<0.9.21`，项目 requirements 已说明较新 Linux wheel 可能包含不兼容的 AVX-512 指令。

### 4.2 ARM64 CPU PyTorch

不要走默认 PyPI CUDA Torch 路径。先从 PyTorch 官方 CPU wheel 源取得与本机 ARM64 和 Python 3.12 匹配的 `torch-2.10.0+cpu-cp312-cp312-linux_aarch64.whl`，核对下面的大小和 SHA256，再从下载文件所在目录安装。此前临时文件位于 `/tmp`，现已被系统清理，不能直接复用：

```bash
sha256sum /path/to/torch-2.10.0+cpu-cp312-cp312-linux_aarch64.whl
uv pip install \
  --python $VOICEBOX_WORK/github/voicebox/backend/venv/bin/python \
  /path/to/torch-2.10.0+cpu-cp312-cp312-linux_aarch64.whl
```

本次已校验的 wheel：

```text
size:   146511851 bytes
SHA256: 8de5a36371b775e2d4881ed12cc7f2de400b1ad3d728aa74a281f649f87c9b8c
```

检查：

```bash
$VOICEBOX_WORK/github/voicebox/backend/venv/bin/python -I -c \
  'import torch; print(torch.__version__, torch.cuda.is_available())'
```

预期结果为 `2.10.0+cpu` 和 `False`。

### 4.3 Kokoro 及英语前处理

Kokoro 是本机 CPU 路径实际验证的引擎：

```bash
UV_HTTP_TIMEOUT=600 uv pip install \
  --python $VOICEBOX_WORK/github/voicebox/backend/venv/bin/python \
  'kokoro>=0.9.4' \
  'torch==2.10.0+cpu' \
  'numpy>=1.24,<2' \
  'transformers<=4.57.6'
```

项目 requirements 还要求 `misaki[en,ja,zh]` 和 `en_core_web_sm`。本次实际环境确认版本为：

```text
kokoro==0.9.4
misaki==0.9.4
transformers==4.57.6
huggingface-hub==0.36.2
spacy==3.8.18
en-core-web-sm==3.8.0
```

英语模型可使用官方 release wheel 安装。本次从 `explosion/spacy-models` 的 GitHub Release `en_core_web_sm-3.8.0` 取得 asset ID `195734380`，文件大小为 `12806118` 字节；官方 API 未提供 SHA256 digest，所以仅核对了大小和 ZIP 完整性。临时 wheel 已被系统清理，重装时先重新下载，再安装：

```bash
gh api repos/explosion/spacy-models/releases/assets/195734380 \
  -H 'Accept: application/octet-stream' \
  > /tmp/en_core_web_sm-3.8.0-py3-none-any.whl
$VOICEBOX_WORK/github/voicebox/backend/venv/bin/python -I - <<'PY'
from pathlib import Path
from zipfile import ZipFile
p = Path('/tmp/en_core_web_sm-3.8.0-py3-none-any.whl')
assert p.stat().st_size == 12806118
with ZipFile(p) as z:
    assert z.testzip() is None
PY
uv pip install \
  --python $VOICEBOX_WORK/github/voicebox/backend/venv/bin/python \
  --no-deps /tmp/en_core_web_sm-3.8.0-py3-none-any.whl
```

缺少该模型时，Misaki 英语 G2P 会在第一次生成时调用 `spacy.cli.download()`，本机会因网络/SSL 问题直接失败；必须在运行前安装。

## 5. 模型和音色缓存

已使用的 Kokoro 模型：

```text
hexgrad/Kokoro-82M
```

本次缓存中已有：

- Kokoro 82M 主模型，约 312.555 MB
- Whisper Base，约 1112.268 MB（本次语音 smoke test 未使用）

仅加载 Kokoro：

```bash
curl --fail-with-body -X POST \
  http://127.0.0.1:17493/models/load \
  -H 'content-type: application/json' \
  -d '{"model_name":"kokoro"}'
```

预期：

```json
{"message":"Model kokoro loaded successfully"}
```

Kokoro 主模型缓存不等于 preset voice 已缓存。第一次生成 `af_heart` 时，还需要下载：

```text
voices/af_heart.pt
```

本次仅补齐这个音色文件：

```bash
HF_HUB_OFFLINE=0 \
HF_HUB_DISABLE_XET=1 \
HF_HUB_DOWNLOAD_TIMEOUT=60 \
$VOICEBOX_WORK/github/voicebox/backend/venv/bin/python -I -c \
  'from huggingface_hub import hf_hub_download; print(hf_hub_download("hexgrad/Kokoro-82M", "voices/af_heart.pt"))'
```

如果环境设置了 `HF_HUB_OFFLINE=1`，该步骤会失败；只在明确需要下载时临时设置 `HF_HUB_OFFLINE=0`，不要修改项目源码。

## 6. MUSA M1000 适配

本机系统 Python 提供 `torch==2.11.0.post1+musa5.2.1mp22` 和 `torch_musa`。Voicebox 的 CPU venv 不能与 MUSA Torch 混装，因此 MUSA 运行使用系统 Python，并把 Voicebox venv 的非 Torch 依赖作为额外 site-packages 提供给测试进程。

当前代码采用显式 opt-in：

- `get_torch_device(allow_musa=True)` 在 `torch_musa` 可用时返回 `musa`。
- 只有 Kokoro 请求 `allow_musa=True`；未验证的其他后端不会自动切到 MUSA。
- `empty_device_cache()` 和 `manual_seed()` 已覆盖 MUSA。
- Kokoro 模型主体在 MUSA 执行。
- Kokoro 的逆 STFT 使用复数张量，而当前 MUSA 运行时不支持 `ComplexFloat`；适配代码只把这一步放到 CPU，再把结果送回 MUSA，其他模型计算仍在 MUSA。
- LuxTTS 上游 GPU 路径只声明 CUDA/MPS，尚未把它标记为 MUSA 可用，当前仍使用 CPU ONNX 路径。

已验证的 MUSA 中文生成命令：

```bash
HF_HOME=$HF_HOME \
HF_HUB_OFFLINE=1 \
/usr/bin/python3 -I $VOICEBOX_WORK/voicebox-tests/test_musa_kokoro.py
```

实际结果：

```text
torch 2.11.0.post1+musa5.2.1mp22
musa_available True
device musa
sample_rate 24000
duration 2.06
peak 0.3415454030036926
rms 0.065365269780159
finite True
```

输出文件：

```text
$VOICEBOX_WORK/data/generations/kokoro-musa-zh-test.wav
```

设备选择回归测试结果：`10 passed`。CPU venv 测试需设置 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`，避免系统 `torch_musa` 自动加载到 `torch==2.10.0+cpu`。

## 7. 启动后端

CPU 版本必须从 `$VOICEBOX_WORK` 启动，以使用已有的 `$VOICEBOX_WORK/data/voicebox.db`：

```bash
cd $VOICEBOX_WORK
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
PYTHONPATH=$VOICEBOX_WORK/github/voicebox \
  $VOICEBOX_WORK/github/voicebox/backend/venv/bin/uvicorn \
  backend.main:app \
  --host 127.0.0.1 \
  --port 17493
```

MUSA 版本使用系统 Python 和独立端口进行验证，不能将 MUSA Torch 装进 CPU venv：

```bash
HF_HOME=$HF_HOME \
HF_HUB_OFFLINE=1 \
/usr/bin/python3 -I $VOICEBOX_WORK/voicebox-tests/server_musa.py
```

检查：

```bash
curl --fail-with-body http://127.0.0.1:17493/health
```

```bash
cd $VOICEBOX_WORK/github/voicebox/web
node node_modules/vite/bin/vite.js \
  --host 127.0.0.1 \
  --port 5173
```

检查：

```bash
curl --fail-with-body http://127.0.0.1:5173/ -o /dev/null -w '%{http_code}\n'
```

预期为 `200`。

## 8. 真实 API 语音验证

测试 profile 已存在：

```text
id: <generation-id>
name: Voicebox CPU Smoke Test
language: en
voice_type: preset
preset_engine: kokoro
preset_voice_id: af_heart
default_engine: kokoro
```

不要重复创建 profile。真实生成请求：

```bash
$VOICEBOX_WORK/github/voicebox/backend/venv/bin/python -I - <<'PY'
import io
import time
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

profile = "<generation-id>"
response = httpx.post(
    "http://127.0.0.1:17493/v1/audio/speech",
    json={
        "model": "kokoro",
        "voice": profile,
        "input": "Hello. Voicebox is running locally on this computer.",
        "response_format": "wav",
    },
    timeout=180,
)
print("HTTP", response.status_code)
response.raise_for_status()
audio, sample_rate = sf.read(io.BytesIO(response.content))
print("sample_rate", sample_rate)
print("seconds", len(audio) / sample_rate)
print("peak", float(np.max(np.abs(audio))))
assert len(audio) > sample_rate
assert np.isfinite(audio).all()
assert np.max(np.abs(audio)) > 0.001
sf.write("/tmp/voicebox-cpu-smoke.wav", audio, sample_rate)
PY
```

本次重启后重新生成结果：

```text
HTTP 200
elapsed: 11.83 seconds
sample_rate: 24000 Hz
seconds: 2.96
peak: 0.673004150390625
/tmp/voicebox-cpu-smoke.wav: 142124 bytes
```

为避免 `/tmp` 清理导致文件消失，本次同时保存了一份持久副本：

```text
$VOICEBOX_WORK/data/generations/voicebox-cpu-smoke.wav
```

## 9. Web 验证结果

已验证 Web 生成页可以：

1. 选择 `Voicebox CPU Smoke Test`。
2. 输入测试文本。
3. 点击“生成语音”。
4. 在历史列表出现约 2 秒的生成记录。
5. 点击播放后按钮切换为暂停，播放进度开始前进。
6. 新的浏览器控制台错误为空。

Web 页面：

```text
http://127.0.0.1:5173/
```

## 10. 已遇到的故障和处理

### 10.1 完整 requirements 不适合作为第一步

完整 requirements 会拉取 Qwen、LuxTTS、LinaCodec、Chatterbox、TADA 等多个引擎及其 Git/模型依赖，下载量大，并且在本机网络条件下出现超时。处理方式是先按本文安装最小后端依赖，仅在真实路径证明需要时补 Kokoro 依赖。

### 10.2 运行中更新依赖导致旧进程模块混用

Kokoro 安装期间曾出现：

```text
cannot import name 'XetAuthorizationError' from 'huggingface_hub.errors'
```

原因是后端进程仍持有依赖更新前的模块。处理方式是停止自己启动的旧 Uvicorn，再用同一工作目录重新启动；不要在进程运行期间假设已安装的模块会自动刷新。

### 10.3 缺少英语 spaCy 模型

第一次生成时出现 Misaki 调用 `spacy.cli.download()` 并因 SSL/网络失败。处理方式是预先安装官方 `en_core_web_sm==3.8.0` wheel。

### 10.4 Kokoro 音色文件缺失

主模型加载成功后，第一次生成仍失败：

```text
voices/af_heart.pt
OfflineModeIsEnabled
```

原因是主权重和 preset voice 是不同缓存文件。处理方式是仅下载 `voices/af_heart.pt`，而不是重新下载完整模型。

### 10.5 HTTP 成功判断

不要仅依赖 shell 命令退出码或 `curl` 未加 `--fail` 的结果。语音验收必须同时检查：

- HTTP 状态为 200
- `audio/wav`
- WAV 可解码
- 采样率和时长合理
- 样本为有限数值
- 峰值大于静音阈值

## 11. 当前运行边界

已验证：

- ARM64 Linux CPU-only PyTorch
- FastAPI/Uvicorn 实际服务启动
- SQLite 数据库初始化和持久数据目录
- `/health`、`/openapi.json`、profiles 等真实 HTTP 路由
- Kokoro 82M 模型加载
- Kokoro 英语 `af_heart` 预设音色生成有效非静音 WAV
- Kokoro 中文 `zf_xiaobei` 在 CPU 和 MUSA 路径生成有效非静音 WAV
- MUSA 版本真实 `/health` 和 `/v1/audio/speech` 响应
- Web 生成历史和浏览器播放状态

尚未验证，不应据此声称可用：

- LuxTTS 的 MUSA 推理；当前仅验证 CPU ONNX 路径
- Qwen、Chatterbox、TADA、OmniVoice 等其他 TTS 引擎的完整推理
- 音乐生成
- Whisper 转写作为 Voicebox 功能
- 完整 Tauri 桌面 GUI 构建和运行
- 生成音频的主观听感或发音质量

## 12. 常用重启命令

后端：

```bash
cd $VOICEBOX_WORK
PYTHONPATH=$VOICEBOX_WORK/github/voicebox \
  $VOICEBOX_WORK/github/voicebox/backend/venv/bin/uvicorn \
  backend.main:app --host 127.0.0.1 --port 17493
```

Web：

```bash
cd $VOICEBOX_WORK/github/voicebox/web
node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5173
```

健康检查：

```bash
curl --fail-with-body http://127.0.0.1:17493/health
curl --fail-with-body http://127.0.0.1:5173/ -o /dev/null -w '%{http_code}\n'
```
