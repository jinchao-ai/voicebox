# Voicebox 中文配音、音色克隆与音乐合成测试报告

测试日期：2026-11-14

项目：`jamiepine/voicebox`
固定提交：`8af7efe62fab8d33e2a5dfbedabaa45f68a5184f`
平台：ARM64 Linux
推理环境：Python 3.12.13、CPU PyTorch `2.10.0+cpu`；Kokoro MUSA 验证使用系统 Python `torch==2.11.0.post1+musa5.2.1mp22`
GPU：MUSA M1000；CPU 虚拟环境与系统 MUSA Torch 隔离，未将其他模型的结果冒充为已支持。

## 一、结论摘要

| 能力 | 结果 | 结论 |
|---|---|---|
| 中文配音 | 通过 | Kokoro 中文预设音色 `zf_xiaobei` 已真实生成可播放 WAV |
| 任意参考音频音色克隆 | 技术链路通过 | LuxTTS 已使用中文参考音频完成编码和生成；尚未进行人工听感或说话人相似度评分 |
| 中文音色克隆配音 | 部分通过 | LuxTTS 生成的中文短句能被 Whisper 识别，但文本准确度和中文自然度还需人工试听；LuxTTS 官方定位偏英语 |
| Qwen3-TTS 中文配音 | 通过 | 0.6B 和 1.7B Base 均已通过真实 CPU FastAPI/Uvicorn HTTP/WAV 验收；未将该结论外推到 CustomVoice、VoiceDesign 或 MUSA |
| Qwen3-TTS 参考音频克隆 | 技术链路通过 | 0.6B 和 1.7B Base 均已完成真实 HTTP/WAV 链路；默认 ICL 模式的文本条件边界、中文可懂度和音色相似度仍未达到生产结论 |
| 音乐合成 | 未通过/未测试 | Voicebox 的音乐模型不是当前已验证路径；HeartMuLa 目录只有约 12 KB 的 refs 指针，没有权重 |
| MUSA 加速 | Kokoro 已验证 | Kokoro 主体在 MUSA M1000 推理，复数逆 STFT 在 CPU；真实 FastAPI 语音接口已返回有效 WAV，其他引擎尚未验证 |

推荐：如果当前目标是中文配音，先使用 Kokoro 中文预设音色；如果必须克隆指定人物音色，使用 LuxTTS 做英语或技术验证，中文正式生产前应换用明确支持中文零样本克隆的模型并单独评测。

## 二、已生成的测试文件

文件均保存在持久目录 `$VOICEBOX_DATA/generations/`，没有依赖 `/tmp`：

- `kokoro-zh-xiaobei-test.wav`
  - Kokoro 中文预设音色 `zf_xiaobei`
  - 24,000 Hz
  - 7.82 秒
  - 峰值 `0.493826`
  - RMS `0.07158`
  - 有限数值、非静音
- `luxtts-zh-clone-test.wav`
  - LuxTTS 使用参考音频生成
  - 48,000 Hz
  - 2.848 秒
  - 峰值 `0.279171`
  - RMS `0.05051`
  - 有限数值、非静音

参考音频为已有中文 profile `test-profile` 的录音：

`$VOICEBOX_DATA/profiles/<profile-id>/<sample-id>.wav`

该录音约 28.98 秒，不能据此声称已经克隆了当前用户的声音；它只用于验证技术链路。

## 三、中文配音测试

### 3.1 Kokoro

测试文本：

> 大家好，这里是一段中文配音测试。今天的天气很好，我们来听听声音是否自然。

配置：

- 模型：Kokoro-82M
- 音色：`zf_xiaobei`
- 语言：`zh`
- 设备：CPU

客观结果：

- 生成成功，WAV 可解码。
- 采样率为 24 kHz。
- 音频非静音且数值有限。
- 使用本地 Whisper Base 对生成音频回听转录，结果为：

```text
大家好,这里是一段中文配音测试。今天的天气很好,我们来听听声音是否自然。
```

判断：中文文本可懂度通过。Kokoro 的音色是预设音色，不是任意参考音频克隆。

首次测试曾因 `misaki.zh` 缺少 `ordered-set` 失败；补充 `ordered-set==4.1.0` 后成功。该依赖应记录在后续部署步骤中。

### 3.2 中文音色选择

Voicebox 源码声明了以下 Kokoro 中文预设音色：

- 女性：`zf_xiaobei`、`zf_xiaoni`、`zf_xiaoxiao`、`zf_xiaoyi`
- 男性：`zm_yunjian`、`zm_yunxi`、`zm_yunxia`、`zm_yunyang`

本次实际下载并使用的是 `zf_xiaobei.pt`。其他音色只完成源码清单确认，未逐一下载和试听，不能宣称全部已验证。

## 四、LuxTTS 音色克隆测试

### 4.1 安装与模型

已安装并固定 CPU 路径：

- `torch==2.10.0+cpu`
- `torchaudio==2.10.0+cpu`
- `piper-phonemize==1.5.9`，ARM64 wheel SHA256：
  `1acb99becaf362d7759c6c61b4a8d6ac01d2d944478116fe47e2b4af2f33672c`
- `zipvoice==0.0.11`，来自 LuxTTS commit `28ae6a61151684fffc9d1a7aa15eafa02286fe0b`
- `linacodec==0.0.11`，来自 LinaCodec commit `c0ae7c7285e121475c27592cfbb600624b714290`
- `onnxruntime==1.32.0`

LuxTTS 本地权重目录：

`$VOICEBOX_WORK/luxtts-assets/`

已校验的主要文件：

- `fm_decoder.onnx`：477,534,010 bytes
- `text_encoder.onnx`：17,633,735 bytes
- `vocoder/vocos.bin`：63,972,079 bytes

本次使用的 SHA256：

```text
4510d4f5f049f14ef80207fca695e13c820e2cea61635f402954950bc62b1e3c  fm_decoder.onnx
495eca2d5f8a911f5c361bcce5bd55cdd26ce3e9bf1d3c29eb974861  text_encoder.onnx
116b9875a0369d6a0156d752b4548121fe75fdc81d39943e81c46ac9bfa72d11  vocoder/vocos.bin
```

### 4.2 实际测试过程

- 使用本地参考音频，不使用用户未提供的私人录音。
- 使用已有本地 Whisper Base 作为参考音频转录器。
- 使用 LuxTTS CPU ONNX 推理路径。
- 参考音频编码耗时约 8.15 秒。
- 模型加载耗时约 2.89 秒。
- 生成耗时约 3.11 秒。
- 输出采样率 48 kHz，时长 2.848 秒，非静音。

测试文本：

> 这是一个中文声音克隆测试。

本地 Whisper Base 对输出的回听转录为：

```text
这是一个中文声音课龙测试
```

判断：

1. 参考音频编码、说话人提示提取、条件生成和 WAV 输出完整通过。
2. 输出中文基本可辨，但短句中“克隆”被识别成“课龙”，说明不能仅凭当前一次样本宣称中文生产质量足够。
3. 本次没有人工听感评分，也没有声纹相似度模型评分，因此只能报告“克隆技术链路通过”，不能报告具体相似度百分比。
4. LuxTTS 的官方和项目定位偏英语；它适合先验证克隆能力，不是当前中文配音的首选生产模型。

### 4.3 复测结果与可用性边界

本次使用同一份本地参考音频重新冷启动 LuxTTS CPU 路径：

- 模型加载：3.06 秒。
- 参考音频编码：9.07 秒。
- 中文生成：3.73 秒；48 kHz、2.848 秒；峰值 `0.268008`、RMS `0.046455`、有限数值。
- 英文生成：4.88 秒；48 kHz、4.928 秒；峰值 `0.236915`、RMS `0.031370`、有限数值。
- 本地 Whisper Base 对中文复测的转录为“这是一次中文音色克龙负册”，英文复测基本识别为 “And this is a second voice cloning test.”

复测文件：

```text
$VOICEBOX_WORK/data/generations/luxtts-zh-clone-rerun.wav
$VOICEBOX_WORK/data/generations/luxtts-en-clone-rerun.wav
```

因此结论是：**LuxTTS 在本机 ARM64 Linux CPU 上可以真实生成语音，并完成参考音频条件克隆；英文链路更可信，中文可生成但当前不能作为中文高质量生产结论。**

另有一个部署边界：`zipvoice==0.0.11` 的 CPU 加载器会忽略传入的本地 `model_path`，强制调用 `snapshot_download("YatharthS/LuxTTS")`。联网首次启动可以按仓库名下载；离线复测必须让该调用解析到已准备好的本地 snapshot，并同时提供本地 Whisper 缓存。这个问题不影响已经验证的生成结果，但会影响“只依赖本地文件”的冷启动复现。

### 4.4 Web UI 修复后的复测

此前 Web UI 的两次 LuxTTS 失败，根因是 CPU loader 强制访问 Hugging Face，而当时进程无法访问 Hub；不是参考音频编码或声码器生成失败。后端现在支持以下本地离线配置：

```bash
HF_HUB_OFFLINE=1 \
VOICEBOX_LUXTTS_MODEL_PATH=$VOICEBOX_WORK/luxtts-assets \
VOICEBOX_LUXTTS_WHISPER_MODEL_PATH=$HF_HOME/hub/models--openai--whisper-base/snapshots/e37978b90ca9030d5170a5c07aadb050351a65bb
```

配置后通过真实 Web UI 完成了以下流程：

1. 打开 `http://127.0.0.1:5173/`，选择已有 `test-profile` 声音档案。
2. 选择 `LuxTTS`，语言下拉显示 `Chinese` 和 `English`，保持 `Chinese` 后提交 `这是中文声音克隆的新界面测试。`。
3. 页面从“生成中”变为 `test-profile / zh / LuxTTS / 0:03` 的可播放结果。
4. 播放器进入 `Playing`，浏览器控制台无错误。

截图证据：`$VOICEBOX_WORK/voicebox-luxtts-zh-language.png`。中文选项和生成链路已通过真实 UI 验收，但不能据此把 LuxTTS 宣称为中文高质量生产模型。

新增回归测试 `backend/tests/test_luxtts_local_assets.py`，使用模拟加载器验证本地资产与 Whisper 的后端 patch 接线，以及非 CPU 设备拒绝本地 ONNX 资产；该测试不执行真实 ZipVoice loader。真实模型加载与生成由上述 API/Web UI 验收覆盖。定向测试结果为 `12 passed, 1 warning`；项目 venv 本身未安装 pytest。

### 4.5 当前进程环境回归

此前再次失败的两次 LuxTTS 请求发生在旧 API 进程中，历史错误为离线模式下找不到 `YatharthS/LuxTTS` 的缓存 snapshot。检查确认旧进程没有传入 `VOICEBOX_LUXTTS_MODEL_PATH` 和 `VOICEBOX_LUXTTS_WHISPER_MODEL_PATH`。

使用本地资产重新启动同一 CPU FastAPI/Uvicorn 入口后，在真实 Web UI 选择 `test-profile`、`Chinese`、`LuxTTS`，提交：

> 这是一次 LuxTTS 中文声音克隆回归测试。

真实结果：

- 服务日志：`Loading LuxTTS on cpu from $VOICEBOX_WORK/luxtts-assets`。
- 服务日志：`LuxTTS loaded successfully`。
- `POST /generate`：`200 OK`。
- 任务状态：`completed`，生成耗时 `6.378666666666667` 秒。
- `GET /audio/<generation-id>`：`200 OK`，`audio/x-wav`。
- 音频：`$VOICEBOX_WORK/data/generations/<generation-id>.wav`。

`python -I` 客观验收：

```text
channels: 1
sample_width: 2 bytes
sample_rate: 48000 Hz
frames: 306176
duration: 6.379 seconds
finite: true
peak: 0.850006
RMS: 0.099942
non_silent: true
```

页面最终显示 `test-profile zh LuxTTS 0:06` 可播放结果。因此，LuxTTS 当前失败是运行进程环境缺少本地路径变量，不是本地模型资产、参考音频编码或生成链路失败。该结论仍不代表中文听感达到生产质量。

### 5.1 本地权重、隔离目录与请求格式

本次没有把已有的普通 Qwen LLM 缓存当作 TTS 权重使用。通过独立下载脚本和新的空目录取得了完整的 Qwen3-TTS 0.6B Base snapshot：

```text
$VOICEBOX_WORK/qwen3tts-0.6b-base-download
```

该目录包含主模型和 speech tokenizer 权重，以及 `config.json`、`generation_config.json`、`preprocessor_config.json`、`tokenizer_config.json`、`vocab.json`、`merges.txt` 和 `speech_tokenizer/` 配置。主要权重大小为：

- `model.safetensors`：1,829,344,272 bytes
- `speech_tokenizer/model.safetensors`：682,293,092 bytes

下载脚本位于独立目录 `$VOICEBOX_WORK/voicebox-tests/download_hf_snapshot.py`；读取下载文件的检查使用了 `python -I`，没有从模型目录运行解释器或构建工具。

Voicebox 后端通过按模型尺寸区分的环境变量接入本地 snapshot：

```bash
VOICEBOX_QWEN_0_6B_MODEL_PATH=$VOICEBOX_WORK/qwen3tts-0.6b-base-download
```

同时修正了本地路径的缓存预检：本地目录直接检查权重文件，Hugging Face repo ID 仍使用原有 `is_model_cached()` 逻辑。这样 `/generate/stream` 的预检和 `Qwen3TTSModel.from_pretrained()` 使用同一个本地路径，不会把绝对路径误解释为 Hub repo ID。

本次真实请求均使用 `test-profile` profile：

```json
{
  "profile_id": "<profile-id>",
  "language": "zh",
  "engine": "qwen",
  "model_size": "0.6B",
  "normalize": true
}
```

### 5.2 中文配音真实 HTTP 结果

- 入口：CPU FastAPI/Uvicorn `http://127.0.0.1:17493`
- 路由：真实 `POST /generate/stream`
- 启动时使用 `HF_HUB_OFFLINE=1` 和本地快照环境变量
- 服务日志确认 `TTS model 0.6B loaded successfully`
- HTTP 响应：`200 OK`，`content-type: audio/wav`
- 输出：`$VOICEBOX_WORK/data/generations/qwen3tts-zh-0.6b.wav`

`python -I` WAV 验收结果：

```text
channels: 1
sample_width: 2 bytes
sample_rate: 24000 Hz
frames: 178560
duration: 7.44 seconds
finite: true
peak: 0.832428
RMS: 0.100000
non_silent: true
```

结论：Qwen3-TTS 0.6B Base 的中文配音已通过 Voicebox 真实 HTTP 和音频客观验收。该结论不外推到 1.7B、CustomVoice、VoiceDesign 或 MUSA。

### 5.2.1 Web UI 回归

首次在 Web UI 提交时，API 正在重启切换本地 LuxTTS 环境，任务最终记录为 `Server was shut down during generation`；这不是 Qwen 推理错误。保持同一 API 进程运行后，通过真实 Web UI 对该任务执行 Retry，页面显示 `test-profile zh Qwen 0.6B 0:04` 可播放结果。

本次重试证据：

- 服务日志：`Loading TTS model 0.6B on cpu...`、`TTS model 0.6B loaded successfully`。
- 任务状态：`completed`，错误为 `null`。
- `GET /audio/<generation-id>`：`200 OK`，`audio/x-wav`。
- 音频：`$VOICEBOX_WORK/data/generations/<generation-id>.wav`。

`python -I` 客观验收：

```text
channels: 1
sample_width: 2 bytes
sample_rate: 24000 Hz
frames: 97920
duration: 4.08 seconds
finite: true
peak: 0.522247
RMS: 0.062844
non_silent: true
```

### 5.2.2 Qwen3-TTS 1.7B Base 真实 CPU 验证

通过本机 Clash HTTP 代理下载到新的独立目录：

```text
$VOICEBOX_WORK/qwen3tts-1.7b-base-download
```

下载目录约 4.3 GB，包含：

- `model.safetensors`：3,857,413,744 bytes
- `speech_tokenizer/model.safetensors`：682,293,092 bytes
- `config.json`、tokenizer 和 speech tokenizer 配置

未替换当前运行中的 Voicebox API；使用独立 CPU FastAPI/Uvicorn 入口 `127.0.0.1:17495`，并设置 `VOICEBOX_QWEN_1_7B_MODEL_PATH` 指向该目录。健康检查返回真实 HTTP `200`，服务日志确认 `GPU: None (CPU only)`。

#### 中文配音

提交文本：`这是一次 Qwen3-TTS 1.7B 中文配音验证。`

- `POST /generate`：`200 OK`，任务状态 `completed`。
- 服务日志：`Loading TTS model 1.7B on cpu...`、`TTS model 1.7B loaded successfully`。
- `GET /audio/<generation-id>`：`200 OK`，`audio/x-wav`。
- 输出：`$VOICEBOX_WORK/data/generations/<generation-id>.wav`。

`python -I` 客观验收：

```text
channels: 1
sample_width: 2 bytes
sample_rate: 24000 Hz
frames: 115200
duration: 4.8 seconds
finite: true
peak: 0.735718
RMS: 0.100000
non_silent: true
```

#### 参考音频克隆

使用同一 `test-profile` profile 的本地参考音频，提交文本：`这是一次 Qwen3-TTS 1.7B 中文声音克隆验证。`

- `POST /generate`：`200 OK`，任务状态 `completed`。
- `GET /audio/<generation-id>`：`200 OK`，`audio/x-wav`。
- 输出：`$VOICEBOX_WORK/data/generations/<generation-id>.wav`。

`python -I` 客观验收：

```text
channels: 1
sample_width: 2 bytes
sample_rate: 24000 Hz
frames: 138240
duration: 5.76 seconds
finite: true
peak: 0.834991
RMS: 0.100000
non_silent: true
```

结论：Qwen3-TTS 1.7B Base 已在本机 ARM64 CPU 上通过真实 Voicebox HTTP 的中文配音和参考音频克隆技术链路。当前没有人工听感评分或声纹相似度评分，因此不能据此宣称中文生产质量或已经克隆当前用户声音。临时 17495 验证服务已关闭，现有 17493、17494、5173 服务未被替换。

## 5.3 参考音频 voice clone 真实 HTTP 结果

使用同一个 `test-profile` profile 的本地参考音频：

```text
`$VOICEBOX_DATA/profiles/<profile-id>/<sample-id>.wav`
```

参考文本来自 `profile_samples` 数据库记录；参考录音约 28.98 秒。提交文本为：`这是一次 Qwen3-TTS 中文声音克隆验证。`

- 路由：真实 `POST /generate/stream`
- HTTP 响应：`200 OK`，`content-type: audio/wav`
- 输出：`$VOICEBOX_WORK/data/generations/qwen3tts-zh-0.6b-clone.wav`

`python -I` WAV 验收结果：

```text
channels: 1
sample_width: 2 bytes
sample_rate: 24000 Hz
frames: 180480
duration: 7.52 seconds
finite: true
peak: 0.838623
RMS: 0.100000
non_silent: true
```

结论：默认 ICL 模式下，Qwen3-TTS 0.6B Base 的参考音频编码、中文条件生成和 WAV 输出技术链路已通过，但回听发现参考文本泄漏，不能将其视为中文高质量克隆结果。参考音频属于已有 `test-profile` profile，仅用于验证技术链路，不能据此声称已经克隆当前用户的声音；本次也没有进行人工听感或声纹相似度评分。

### 5.4 参考文本泄漏对照实验

对数据库中的参考音频执行本地 Whisper 回听后，识别内容覆盖约 28.98 秒录音，而 `profile_samples.reference_text` 只有 118 个字符并在“不过，现在”处截断。该文本与整段录音不完整对齐，是默认 ICL 模式把参考语句带入输出的主要已确认原因。

为区分 ICL 文本条件与纯音色条件，增加了最小环境开关 `VOICEBOX_QWEN_X_VECTOR_ONLY_MODE=1`，默认值仍为关闭；随后重新启动真实 CPU FastAPI/Uvicorn，并通过 `POST /generate/stream` 生成：

- HTTP 响应：`200 OK`，`content-type: audio/wav`
- 输出：`$VOICEBOX_WORK/data/generations/qwen3tts-zh-0.6b-clone-xvector.wav`
- 采样率：24 kHz；时长：4.64 秒；peak：`0.587677`；RMS：`0.100000`
- finite：`true`；non-silent：`true`
- 本地 Whisper 回听：`这是一次QN TTS中文声音客龙验证`

该对照消除了输出前部的参考音频文本，但“Qwen3-TTS”和“克隆”的识别仍有误差，也没有人工听感或声纹相似度评分。因此当前结论是：x-vector-only 模式更适合作为该参考音频的下一步默认候选，但还不能宣称中文生产质量或已克隆当前用户声音。

首次真实请求在缓存预检阶段返回 HTTP 400，原因是本机没有 Qwen3-TTS snapshot；已有 `models--Qwen--Qwen3-1.7B` 目录属于普通 Qwen LLM，且含未完成文件，不能作为 TTS 权重。

取得完整 0.6B TTS snapshot 后，目录级符号链接仍会被 `Path.rglob()` 的缓存检查跳过，因此改为真实 revision 目录加文件级符号链接。随后发现离线加载仍把 `Qwen/Qwen3-TTS-12Hz-0.6B-Base` 当作 Hub repo ID，导致 Transformers 报 `LocalEntryNotFoundError`。最小修复是增加 `VOICEBOX_QWEN_0_6B_MODEL_PATH`（及对应的 1.7B 变量）并让缓存预检识别本地目录；修复后模型从本地 snapshot 加载，真实中文配音和 voice clone 均返回 200。

CPU 推理期间出现的 `sox: not found` 和 `flash-attn is not installed` 仅为性能/可选依赖警告，没有阻止模型加载或音频生成。

## 六、音乐合成

本次没有把音乐合成误报为可用，原因如下：

- Voicebox 的已注册 TTS 引擎包括 Qwen、LuxTTS、Chatterbox、TADA、Kokoro 和 OmniVoice，但这些是语音合成引擎，不等于音乐生成引擎。
- HeartMuLa 相关目录存在：
  - `models--HeartMuLa--HeartCodec-oss-20260123`
  - `models--HeartMuLa--HeartMuLaGen`
  - `models--HeartMuLa--HeartMuLa-oss-3B-happy-new-year`
- 每个目录当前约 12 KB，实际只有 Hugging Face refs 指针，没有模型权重和可运行 snapshot。
- 因此本次没有执行音乐生成，也没有下载新的大模型。

结论：当前 Voicebox 环境不能证明支持音乐合成。若要实现音乐生成，需要单独选择、下载并验证 HeartMuLa 或其他专门音乐模型，并确认其许可证、ARM64 依赖和 MUSA/CPU 推理路径；这不应与当前 TTS 测试混为一谈。

## 六、其他已缓存模型

以下缓存目录存在，但本次没有在 Voicebox 真实入口中加载，因此不判定为可用：

- Qwen3-TTS 0.6B Base：已通过真实 CPU Voicebox API 的中文配音和参考音频克隆；输出 WAV 已完成客观验收。
- Qwen3-TTS 1.7B Base：已通过真实 CPU Voicebox API 的中文配音和参考音频克隆；输出 WAV 已完成客观验收。
- Whisper Base：约 1.1 GB；已用于离线转录和结果检查，不是 TTS 模型。
- faster-whisper Base：约 142 MB；未作为 Voicebox TTS 使用。
- faster-whisper Small：约 464 MB；未作为 Voicebox TTS 使用。
- Chatterbox、TADA、OmniVoice：当前 venv 未安装对应包，本次未下载权重、未测试。

## 七、MUSA 现状

系统层面已经验证：

- MUSA M1000，64 GiB 显存。
- MUSA 驱动 5.3.0。
- 系统 Python 可导入 `torch_musa`。
- MUSA 张量运算可正常执行。
- Voicebox 的 Kokoro 后端已显式接入 MUSA 设备选择。
- Kokoro 模型主体已在 MUSA 上完成中文推理；因 MUSA 当前不支持 `ComplexFloat`，逆 STFT 在 CPU 执行。
- 真实 FastAPI `/health` 已返回 `gpu_available=true`、`gpu_type=MUSA (M1000)`、`backend_variant=musa`。
- 真实 `/v1/audio/speech` 已返回 24 kHz、非静音、可解码 WAV。

LuxTTS 本次排查结果：

- 系统 MUSA Python 可以导入 `torch_musa` 和已安装的 ZipVoice 模块。
- 本地 LuxTTS 资产只有 `text_encoder.onnx`、`fm_decoder.onnx` 和 Vocos 文件，没有 GPU loader 必需的 `model.pt`。
- CPU ONNX loader 的两个 ONNX Runtime session 都固定使用 `CPUExecutionProvider`，不能通过简单的设备字符串或 Kokoro 的 STFT shim 转到 MUSA。
- 上游 GPU loader 仍按 CUDA/MPS 路径实现，Whisper pipeline、`torch.device(device)`、Vocos 和部分 CUDA 专用 autocast 逻辑都没有经过 MUSA 验证。
- 因此本次没有把 LuxTTS 标记为 MUSA 支持，也没有加入未经真实生成验证的 MUSA fallback。要继续适配，必须先取得包含 `model.pt` 的 GPU 权重，并在隔离的 MUSA Torch 环境逐项处理 ZipVoice、Whisper、Vocos 和音频算子。

当前适配边界：

- 项目 CPU venv 仍使用 `torch==2.10.0+cpu`，不能与系统 MUSA Torch 混装。
- LuxTTS 当前已支持 CPU 中文生成和中文 UI 选项，但仍属于英语侧重、中文质量需单独评估的路径。
- LuxTTS 当前仍使用 CPU ONNX 路径，未声称 LuxTTS 支持 MUSA。
- Qwen、Chatterbox、TADA、OmniVoice 尚未完成 MUSA 或完整 CPU 推理验证。

## 八、服务启动

```bash
cd $VOICEBOX_WORK
PYTHONPATH=$VOICEBOX_WORK/github/voicebox \
  $VOICEBOX_WORK/github/voicebox/backend/venv/bin/uvicorn \
  backend.main:app --host 127.0.0.1 --port 17493
```

Web 服务如需启动：

```bash
cd $VOICEBOX_WORK/github/voicebox/web
node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5173
```

## 九、资源占用与运行建议

2026-11-16 在本机 ARM64 Linux 采集到的资源快照：

```text
物理内存：62 GiB
已使用：51 GiB
可用：约 11 GiB
Swap：37 GiB，其中已使用约 8.2 GiB
```

当时 Voicebox 的 MUSA API、CPU API/LuxTTS API 和 Vite 服务均未运行；最高占用进程是其他项目的 Python/ComfyUI 进程，RSS 约 8.5 GiB。因此不能把这次系统总占用归因于 Voicebox，但当前内存余量不足以安全并行启动多个大模型服务。

模型目录大小和单模型运行时内存不是同一个指标。基于当前 CPU `float32` 加载路径以及已完成的实际启动结果，规划值如下：

| 组件 | 本地目录大小 | 单独运行预计 RAM | 当前结论 |
|---|---:|---:|---|
| Qwen3-TTS 0.6B Base | 约 2.4 GiB | 约 4–7 GiB | 已通过真实 CPU API |
| Qwen3-TTS 1.7B Base | 约 4.3 GiB | 约 10–15 GiB | 已通过真实 CPU API；建议单独运行 |
| LuxTTS ONNX | 约 534 MiB | 约 1.5–3 GiB | CPU 生成链路已通过 |
| Whisper Base | 约 1.1 GiB | 约 1–2 GiB | 用于参考音频转录/提示提取 |
| LuxTTS + Whisper | — | 约 3–5 GiB | 可作为一个独立组合运行 |
| Vite Web UI + FastAPI 空进程 | — | 约 0.2–0.6 GiB | 相比模型占用较小 |

运行建议：

1. Qwen 0.6B、Qwen 1.7B、LuxTTS 不要同时加载；每次只运行一个模型组合。
2. 启动 Qwen 1.7B 前先暂停或关闭其他项目的高内存推理进程，避免进入 Swap 或触发系统内存压力回收。
3. 目前没有必须追加下载的模型；已有 Qwen 0.6B、Qwen 1.7B、LuxTTS、Whisper Base 和 Kokoro 已覆盖当前验证目标。
4. 后续若评估 Chatterbox 或其他模型，应先确认 ARM64 依赖、许可证和实际内存预算，再按独立目录下载并通过真实 FastAPI/Uvicorn 验证。

## 九、当前 GitHub 同步状态

仓库远端为：

```text
origin https://github.com/jamiepine/voicebox.git
fork git@github.com:jinchao-ai/voicebox.git
```

基线提交 `8af7efe` 已存在于上游 GitHub；本次验证改动将提交到分支 `jinchao-ai-voicebox-changes`，并推送到用户 fork 的同名分支。模型权重、生成音频、数据库、凭据和本机私有路径不纳入仓库。

## 十、最终建议

### 现在可以直接做

- 中文短视频、旁白和普通配音：优先使用 Kokoro 中文预设音色。
- 需要更多音色：逐个下载 Kokoro 的其他中文 preset voice，再进行人工试听。
- 英语或技术验证型音色克隆：使用 LuxTTS，并提供至少 3 秒、干净、单人、无背景音乐的参考音频。

### 当前不建议直接用于正式生产

- 使用 LuxTTS 作为中文高质量克隆主力，除非人工试听确认自然度和相似度满足要求。
- 把普通 `Qwen3-1.7B` LLM 缓存或未验证的其他 Qwen 快照直接当作 Qwen3-TTS 可用模型；已验证的是独立目录中的 0.6B 和 1.7B Base snapshot。
- 把 HeartMuLa 空目录指针当作音乐模型已下载。
- 把系统 MUSA 可用等同于 Voicebox 所有模型均支持 MUSA；目前只验证了 Kokoro。

### 下一阶段

1. 如需正式中文音色克隆，优先单独评估明确支持中文 zero-shot cloning 的 Qwen3-TTS、Chatterbox Multilingual 或其他专用模型。
2. 如需音乐生成，单独完成 HeartMuLa 权重下载、许可证核对、模型加载和 WAV/音乐结构验收。
3. 如需让其他模型使用 MUSA，应在隔离环境中逐个验证依赖、算子覆盖及真实音频输出；Kokoro 的适配不能直接复用为其他模型的验收结论。
4. 用户若提供本人授权的参考音频，再使用该音频进行最终声音克隆验收。
