# Google Colab（A100 / L4）Ora GPU 推理端部署与配套电脑连接指南

本目录提供在 **Google Colab（优先 A100 40/80 GB，备选 L4 24 GB；自动拒绝 T4 / <22 GB）** 上部署 `amazon-far/Ora` **9B Policy Server（`--preset real`）** 与官方英文语音服务 **`envs/voice`（`faster-whisper` + `Kokoro-82M`，端口 `8779`）** 的完整启动工具，供 Galbot G1 配套电脑（Companion PC，Ubuntu 24.04 无独显）远程接入。

## 文件清单

- `colab/ora_g1_colab_server.ipynb`：可直接上传至 Google Colab 运行的 `nbformat v4` Notebook（内置表单参数、GPU 自动识别、可选 Google Drive 权重缓存、一键拉起服务与隧道）。
- `colab/start_ora_colab.sh`：与 Notebook 逻辑完全一致的可执行 Shell 脚本，适合 Colab Terminal 或任意 Linux GPU 节点命令行直接运行。
- `scripts/test_remote_ora.py`：配套电脑端远程连通性、协议握手与 RTT 冒烟测试工具。

---

## 1. 服务端口与真实传输协议（基于 `Ora/` 源码实测）

| 服务 | Colab 环回端口 | 真实传输协议 | 健康检查方式 | 推荐公网隧道 |
|---|---|---|---|---|
| **Ora Policy Server** (`serving/sglang/cluster.sh` -> `omni_yam.front` + `serve.py`) | `127.0.0.1:18371`（后端引擎 `:18372`） | **HTTP/1.1 + MsgPack v6 WebSocket 同端口** | `GET /health` -> `200 "ok\n"`；WS 连接首帧即推送 MsgPack `server_hello`；另支持 `GET /image_encoding` | `cloudflared` 免注册 HTTPS/WSS 隧道（`wss://*.trycloudflare.com`） |
| **Ora Voice Worker** (`ora/playground/voice_worker.py`) | `127.0.0.1:8779` | **纯 WebSocket**（JSON 文本 + 二进制音频帧；**无 HTTP `/health`**） | WS 连接首帧即推送 JSON `{"type":"hello",...}`；发送 `{"op":"stats"}` 返回 `{"type":"stats",...}` | `cloudflared` 免注册 HTTPS/WSS 隧道（`wss://*.trycloudflare.com`） |

> 两项对外端口均为标准 HTTP/WebSocket 协议（**非裸 TCP/ZMQ**），因此免注册、零 Token 的 `cloudflared` Quick Tunnel 可原生透传 `https://` 与 `wss://`。若所在网络访问 `trycloudflare.com` 延迟偏高或受限，可切换 `TUNNEL_MODE="ngrok"`（需配置 `NGROK_AUTHTOKEN`）或 `TUNNEL_MODE="none"` 配合自有 SSH 反向隧道 / VPN。

---

## 2. GPU 自动分档策略与实测参数

启动脚本与 Notebook 会通过 `nvidia-smi` 自动检测 GPU 型号、显存与 Compute Capability：

| GPU 档位 | 显存 / 架构 | 精度与 Drafter | SGLang 关键参数（`--preset real`） | 注意力后端 |
|---|---|---|---|---|
| **A100 80GB**（首选） | 80 GiB / SM 8.0 | `--precision bf16` + `Ora-DFlash2-BF16` | `--max-clients 1 --context 131072 -- --mem-fraction 0.72 --prefill-graph breakable` | `OMNI_ATTENTION_BACKEND=flashinfer`（可切 `fa3`/`triton`） |
| **A100 40GB**（推荐） | 40 GiB / SM 8.0 | `--precision bf16` + `Ora-DFlash2-BF16` | `--max-clients 1 --context 65536 -- --mem-fraction 0.72 --prefill-graph breakable` | `OMNI_ATTENTION_BACKEND=flashinfer`（可切 `fa3`/`triton`） |
| **L4 24GB**（备选） | 22.5 GiB / SM 8.9 | `--precision fp8` + **`--drafter none`** | `--max-clients 1 --context 16384 -- --mem-fraction 0.68 --prefill-graph off` | `OMNI_ATTENTION_BACKEND=flashinfer`（或 `triton`） |
| **T4 / <22 GB** | 15–16 GiB / SM 7.5 | **不支持（直接报错中止）** | 无法同时容纳 9B 权重 + KV Cache + Voice（~2.5 GB），且缺少 BF16/FP8 Tensor Core | — |

> **为什么单独安装 `envs/voice`**：`Ora/scripts/playground_setup.sh` 明确禁止将 `--server-only` 与 `--voice` 合并传入，而单独传 `--voice` 会默认启用 `SIM=1` 下载数十 GB ABC 仿真资产。因此启动器先运行 `scripts/playground_setup.sh --server-only --sglang --precision <bf16|fp8> [--skip-drafter]`，再严格按源码方式调用 `uv sync --project envs/voice --python 3.12 --frozen --no-dev`。

---

## 3. 快速上手步骤

### 步骤 A：在 Google Colab 启动推理端

**方式 1（推荐）：使用 Notebook**
1. 将 `colab/ora_g1_colab_server.ipynb` 上传至 [Google Colab](https://colab.research.google.com/)。
2. 菜单选择 **`代码执行程序 -> 更改运行时类型 -> A100 GPU`**（额度不足时选 `L4 GPU`，**切勿选 T4**）。
3. 依次运行 Cell 1–5：
   - **Cell 1**：检查 GPU 型号、显存、驱动并生成推荐配置。
   - **Cell 2**：可选挂载 Google Drive（默认目录 `/content/drive/MyDrive/ora_g1_cache`），避免 Colab 重启后重复下载 10–18 GB 权重。
   - **Cell 3**：克隆 `amazon-far/Ora`，安装 `envs/sglang` 补丁环境、下载/恢复权重并安装 `envs/voice`。
   - **Cell 4**：后台启动 Policy Server（`:18371`）与 Voice Worker（`:8779`）并做本地健康检查。
   - **Cell 5**：开启两条 `cloudflared` 隧道，自动打印配套电脑可直接复制的命令。

**方式 2：在 Colab Terminal / Linux GPU 机使用 Shell 脚本**
```bash
# 一键检测 GPU -> 克隆/安装 -> 启动 Policy + Voice -> 建立 cloudflared 隧道
./colab/start_ora_colab.sh --drive-cache /content/drive/MyDrive/ora_g1_cache

# 实机低延迟模式（推荐：即使 A100 也默认 --drafter none 且 --no-voice，文字打字交互）
./colab/start_ora_colab.sh --low-latency --drive-cache /content/drive/MyDrive/ora_g1_cache

# 常用子命令
./colab/start_ora_colab.sh --detect-gpu     # 仅打印 GPU 检测与解析参数
./colab/start_ora_colab.sh --status         # 查看 tmux 会话、本地健康状态与隧道 URL
./colab/start_ora_colab.sh --stop           # 优雅停止模型、语音服务与隧道
```

> **Google Drive 缓存机制说明**：`Ora/scripts/playground_models.py` 会在 `MODELS_DIR` 内执行 POSIX 硬链接（`hardlink_to`）和 `flock`，Google Drive FUSE 不支持硬链接且随机读慢。因此脚本始终保持 `MODELS_DIR` 位于 Colab 本地 SSD（`/content/Ora/.cache/models`），首次下载完成后用 `cp -rL` 解引用备份至 `DRIVE_CACHE_DIR/models/<component>`，下次启动前直接恢复到本地 SSD，兼顾启动速度与免重复下载；Voice 权重缓存 `HF_HOME` 则直接指向 `DRIVE_CACHE_DIR/hf_home`。

---

### 步骤 B：在配套电脑（Companion PC）做连通性测试并启动 Playground UI

将 Colab Cell 5（或 `start_ora_colab.sh`）输出的两条 `wss://...` 地址复制到配套电脑（`/home/galbot/文档/ora-g1`）：

```bash
# 1. 连通性、协议握手与 RTT 冒烟测试（同时支持 .venv/bin/python 与系统 python3）
.venv/bin/python scripts/test_remote_ora.py \
  --model wss://<policy-tunnel>.trycloudflare.com \
  --voice wss://<voice-tunnel>.trycloudflare.com

# 2. 启动配套电脑 Playground Web UI（浏览器打开 http://127.0.0.1:8770）
./scripts/run_companion_playground.sh \
  --model wss://<policy-tunnel>.trycloudflare.com \
  --voice wss://<voice-tunnel>.trycloudflare.com
```

> Phase 2/3 启动本地 Galbot G1 仿真或真机 Station Server（`:8790`）后，在命令末尾追加 `--station ws://127.0.0.1:8790` 即可。

---

## 4. 跨公网 RTT 与 Playback Speed（速度滑块）调优建议

根据 `Ora/ora/playground/server.py`（`LATE_CHUNKS = 3`、`STATION_MS = 20.0`、`MIN_SPEED = 0.25`）与 `Ora/docs/launch-real-playground.md` 的实时闭环判定规则：
- 在 30 Hz、每个动作块 5 步（`166.7 ms` 播放窗口）下，若网络延迟导致**连续 3 个动作块超时**，Playground 会自动暂停并保持机械臂当前位姿，同时弹窗提示降低播放速度。
- 请参考 `scripts/test_remote_ora.py` 实测的 **HTTP `/health` 中位 RTT** 在浏览器 UI 的 **`Settings -> Control -> Playback Speed`** 中预设初始速度：

| 实测中位 RTT | 推荐初始 Playback Speed | 说明 |
|---|---|---|
| `< 30 ms`（局域网 / 同城直连） | `1.0x` | 可直接全速闭环运行 |
| `30 – 120 ms`（典型 Colab 公网隧道） | **`0.5x`** | 匹配 Ora 官方远端模型建议；稳定后再逐步上调至 `0.6–0.75x` |
| `120 – 250 ms`（跨区公网隧道） | **`0.25x`** | 对应 Ora 最低安全倍速 `MIN_SPEED`，显著减少连续超时停机 |
| `>= 250 ms` | `0.25x`（建议换隧道/节点） | 建议切换 `ngrok` 或低延迟中转 SSH 隧道，确保配套电脑通过 Wi-Fi 出口网络稳定 |

### 低延迟模式（`--low-latency`）与端到端延迟预算

根据上游 `Ora/serving/sglang/README.md` 实测，**DFlash2 drafter** 仅加速文字思考轮，但在动作轮会额外增加约 **`36–40 ms`** 延迟。真机长程控制通常只有少数思考轮、上百个动作轮，因此在 A100 上调试动作控制时推荐传入 **`--low-latency`**（等价于默认 `--drafter none --no-voice`；如需语音演示可额外追加 `--voice`）。

按 Ora 流水线公式 `budget_ms = (4/30*1000) / speed`，扣除 `STATION_MS = 20 ms` 与 `10%` 安全余量后，**端到端 `obs -> action` 总延迟（模型推理 + 公网 RTT）**与可持续无断流倍速的对应上限为：

| 目标 Playback Speed | 单块播放时长 (`5` 步) | 可持续总延迟上限 (`server + net`, 含 1.1× 余量) |
|---|---|---|
| **`0.50x`** | `333 ms` | **`<= 222 ms`**（无余量硬上限 `247 ms`） |
| **`0.40x`** | `417 ms` | **`<= 283 ms`**（无余量硬上限 `313 ms`） |
| **`0.35x`** | `476 ms` | **`<= 326 ms`**（无余量硬上限 `360 ms`） |
| **`0.25x`** | `667 ms` | **`<= 465 ms`**（无余量硬上限 `513 ms`） |

> 别忘了同步在配套电脑 `scripts/run_g1_station.py` 中传入 `--max-speed-scale 0.5`（默认 `0.25` 会静默覆盖 UI 中的更高倍速），并用 `.venv/bin/python scripts/analyze_mcap.py recordings/*.mcap` 复核实际生效倍速与 `underflow` 比例。

---

## 5. 常见故障排查

| 现象 | 可能原因与处理 |
|---|---|
| 启动时提示 `Unsupported GPU ... < 22 GiB` | Colab 分配到了 T4 (16 GB)，请在菜单切换到 **A100** 或 **L4**。 |
| SGLang 启动报 FlashAttention / FlashInfer 内核错误 | 默认在 SM 8.0 / SM 8.9 使用 `flashinfer`；若 Colab 驱动或内核不兼容，可在 Cell 1 将 `ATTENTION_BACKEND` 改为 `"triton"`（脚本会自动通过 `PLAYGROUND_ENGINE_JSON='"attention_backend":"triton"'` 注入，避开 `SglangServingCfg` 的 `fa3/flashinfer` 枚举限制），或在 A100 上尝试 `"fa3"`。 |
| L4 24GB 上同时跑 Policy + Voice 显存吃紧 / OOM | 保持 `--drafter none`、`--context 16384`、`--prefill-graph off`，并将 `VOICE_DEVICE` 设为 `"cpu"`（或将 `--mem-fraction` 降至 `0.64` / 临时设 `ENABLE_VOICE=False`）。 |
| `test_remote_ora.py` 报 `trycloudflare.com` DNS 解析失败或超时 | 新建 Quick Tunnel 需约 3–8 秒完成 DNS 传播，稍候重试；若持续超时，确认配套电脑 Wi-Fi (`wlp4s0`) 外网可用，或改用 `TUNNEL_MODE="ngrok"` / SSH 隧道。 |
| Policy 通过但 Voice 报错或无声音 | Voice Worker 是**纯 WebSocket** 服务，不要用 `curl http://.../health` 测试；用 `test_remote_ora.py --voice wss://...` 检查 `hello` 中的 `transcribe`/`speak` 字段并查看 `Ora/logs/ora-g1-voice.log`。 |
| 出现 `CUDA driver version is insufficient` | `Ora/envs/sglang/pyproject.toml` 锁定 `torch==2.14.1`（`cu130`），需要较新 NVIDIA 驱动（CUDA 13.0，通常 `>= 580`）；请切换最新 Colab GPU 运行时镜像。 |
