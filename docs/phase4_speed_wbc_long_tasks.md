# Galbot G1 × Ora Phase 4 实操手册：提速、Track 1 WBC 对照与长程复杂任务

> **适用范围**：本手册基于已跑通的真机抓放基线（[tabletop_pick_place-20261219T124253Z-bbc3.mcap](../recordings/tabletop_pick_place-20261219T124253Z-bbc3.mcap)、[tabletop_pick_place-20261219T125041Z-0dea.mcap](../recordings/tabletop_pick_place-20261219T125041Z-0dea.mcap)）以及对齐后的 7 项工程决策编写，用于按顺序执行：
> 1. **阶段一**：Colab A100 低延迟提速与 `0.35x–0.50x` 压测
> 2. **阶段二**：Track 1 WBC 独立对照验证（严守腿/头漂移 `≤ 0.03 rad` 硬门槛）
> 3. **阶段三**：更难、更长任务三阶梯推进（长程分拣/计数/打断 → 双臂协同 → 高精度堆叠）

---

## 0. 现状诊断与算力结论

### 实测为什么“慢”？
对两次成功真机录制运行 `.venv/bin/python scripts/analyze_mcap.py recordings/*.mcap` 可知：

| 指标 | `bbc3.mcap` (`replace the bear in the plate`) | `0dea.mcap` (`replace the bear on the table with another one`) |
|---|---:|---:|
| **Colab 推理耗时 (`server total`)** | p50 **`255.6 ms`**（generate `242.1 ms`） | p50 **`254.0 ms`**（generate `241.2 ms`） |
| **隧道网络往返 (`e2e - server`)** | p50 **`223.6 ms`**（p90 `313.1 ms`） | p50 **`222.4 ms`**（p90 `324.6 ms`） |
| **端到端总延迟 (`obs -> action`)** | p50 **`478.0 ms`**（p90 `567.2 ms`） | p50 **`481.1 ms`**（p90 `578.9 ms`） |
| **UI 请求倍速 vs 实际生效倍速** | UI `1.00x` → **实际 `~0.25x`**（被站端 `--max-speed-scale 0.25` 静默限速） | UI `1.00x` → **实际 `~0.25x`** |
| **流水线断流 (`underflows`)** | `91 / 154`（`59.1%`） | `53 / 95`（`55.8%`） |

### 为什么不在 G1 本机（HPU）或当前配套电脑上量化本地部署？
- **G1 HPU（Jetson AGX Orin 64GB）**：Ubuntu 20.04 / CUDA 11.4 / Python 3.8 / SM 8.7 / 显存带宽 `204.8 GB/s`。官方 Ora 量化仅提供 FP8（需 SM 8.9/9.0+）和 NVFP4（Blackwell），推理栈强依赖 CUDA 13 + Python 3.12（不可强行升级 JetPack，以免破坏 `galbot_sdk 1.10.0`）。即使手工移植 W4A16，每步 3 图 ViT + `1069` token prefill 预计仍需 `450–800 ms`，难以快过当前 Colab。
- **当前配套电脑**：AMD Ryzen 7 H 255 + 核显 Radeon 780M（无 NVIDIA 独显，共享内存带宽约 `80 GB/s`），无法运行 CUDA 13 栈；若强行用 CPU/核显跑 9B 多模态，单块耗时将在 `2–5 s` 量级。

因此：**短期继续使用 Google Colab A100**，先压低单步延迟并放开倍速限制；长期若需稳定 `0.75x–1.0x`，再接入局域网/近端独显 GPU 服务器（如 A100/H100/L40S/5090/4090）。

### 端到端延迟与可持续倍速对照表
按 Ora 流水线预算 `budget_ms = (4 / 30 * 1000) / speed`，扣除 `STATION_MS = 20 ms` 与 `10%` 余量：

| 目标 Playback Speed | 单块播放时长 (`5` 步) | 可持续总延迟上限 (`server + net`, 含 1.1× 余量) |
|---|---|---|
| **`0.50x`** | `333 ms` | **`<= 222 ms`**（无余量硬上限 `247 ms`） |
| **`0.40x`** | `417 ms` | **`<= 283 ms`**（无余量硬上限 `313 ms`） |
| **`0.35x`** | `476 ms` | **`<= 326 ms`**（无余量硬上限 `360 ms`） |
| **`0.25x`** | `667 ms` | **`<= 465 ms`**（无余量硬上限 `513 ms`） |

---

## 1. 阶段一：Colab A100 低延迟提速与 `0.35x–0.50x` 压测

### 1.1 启动 Colab 低延迟服务
- **方式 A（Notebook `colab/ora_g1_colab_server.ipynb`）**：
  - 选择 **A100 GPU** 运行时；
  - 确认 Cell 1 已默认为：
    - `LOW_LATENCY_ACTION_MODE = True`（即使 A100 也自动设 `--drafter none`，省掉动作轮约 **`36–40 ms`** 的 DFlash2 额外开销）；
    - `ENABLE_VOICE = False`（调试期省去 `~2.5 GB` 显存与第二条隧道，全程用 Web UI 文字打字打断）。
  - 依次运行 Cell 1–5，记录输出的 `POLICY_WSS`。
- **方式 B（Colab Terminal 脚本）**：
  ```bash
  ./colab/start_ora_colab.sh --low-latency --drive-cache /content/drive/MyDrive/ora_g1_cache
  ```
  > 如需后续演示重新打开语音，去掉 `--low-latency` 或额外追加 `--voice`。

### 1.2 配套电脑连通性与延迟基线测速
```bash
.venv/bin/python scripts/test_remote_ora.py --model wss://<policy-tunnel>.trycloudflare.com
```
记录输出中的 `/health` RTT 中位数与 p90。

### 1.3 放开站端倍速上限并阶梯实测（`0.25x → 0.35x → 0.50x`）
保持 HPU Bridge 运行在 Track 2（`--enable-control --track track2`），配套电脑启动站端时将 `--max-speed-scale` 提高到 **`0.5`**：

```bash
PYTHONPATH=Ora:. .venv/bin/python scripts/run_g1_station.py \
  --station-adapter galbot_g1 \
  --hpu-url tcp://192.168.1.88:8780 \
  --enable-control \
  --track track2 \
  --guardrail-mode tabletop \
  --max-speed-scale 0.5 \
  --record-dir recordings
```

另一个终端启动 Playground UI（不传 `--voice`）：
```bash
./scripts/run_companion_playground.sh \
  --model wss://<policy-tunnel>.trycloudflare.com \
  --station ws://127.0.0.1:8790
```

操作顺序（全程手持物理急停 E-Stop）：
1. 在浏览器 `Settings → Control → Playback Speed` 中**先设为 `0.35`**，录制 1 次简单抓放并停止。
2. 跑复盘脚本：
   ```bash
   .venv/bin/python scripts/analyze_mcap.py recordings/<最新文件>.mcap
   ```
   - 若 `underflows` 明显下降且无明显顿挫，再把 UI `Playback Speed` 升到 **`0.40` → `0.50`** 重复验证。
3. **检查站端日志**：如果看到 `[speed] UI requested ... capped to --max-speed-scale=...`，说明站端上限仍低于 UI 设定。

### 1.4 备选降延迟预案（仅当 `e2e p50` 仍 `> 300 ms` 时启用）
1. **换隧道**：若 `network + overhead` 仍 `> 180 ms`，改用 `TUNNEL_MODE="ngrok"` 或低延迟 SSH 中转隧道测试对比。
2. **切 `yam` 小分辨率**（仅作为对照选项，已留 `--camera-profile yam` 开关）：**真机实测发现** `yam`（头 `512×320` + 双腕 `320×200`）会明显劣化抓取精度，连简单抓放都难以完成；因此日常真机运行应保持默认原分辨率 **`--camera-profile yam_box`**（`960×540` + `2×640×360`）。

---

## 2. 阶段二：Track 1 WBC 独立对照验证

> **目标**：严格验证 `WORKING_MODE` 下 Track 1（`set_end_effector_command` WBC 任务空间 250 Hz 流控）**是否带腿/头随动**，并与 Track 2 对比末端平滑度。  
> **硬门槛**：**腿/头漂移 `≤ 0.03 rad`**；**不修改机器人底层 `wbc/g1.yaml`**。若触发随动且无官方纯锁腿接口，立即切回 `DATA_COLLECTION_MODE` 并锁定 Track 2 为主力轨。

### 2.1 重新部署已对齐护栏的 HPU Bridge
本次升级已修复 HPU Bridge 的 Track 1 护栏坐标系对齐问题（现在按 `mount_link` 换算到指尖 `grasp` 点双重校验 Z-floor、躯干 BBox、工作空间与双手间距，且允许 `mount_link` 在伸手时退到 `workspace_x_min - 0.18 m`），并新增 `--z-margin`、`--max-tcp-step-m`、`--max-joint-step-rad`、`--min-inter-arm-dist` 参数。

先同步代码到 HPU：
```bash
./scripts/deploy_hpu_bridge.sh
```

### 2.2 切换 XCU 至 `WORKING_MODE` 并做只读核验
1. 按 Galbot 官方流程将 XCU 从 `DATA_COLLECTION_MODE` 切至 `WORKING_MODE`（确认 `service_motion_plan` / MPS 启动）。
2. 在 HPU 启动 **只读** Bridge：
   ```bash
   ssh hpu 'cd ~/ora_g1_bridge && LD_LIBRARY_PATH=/data/galbot/lib:${LD_LIBRARY_PATH:-} PYTHONPATH=~/ora_g1_bridge:/data/galbot/lib:${PYTHONPATH:-} python3 -m g1_ora.hpu_bridge.bridge_server --host 192.168.1.88 --port 8780 --readonly --track track1 --config ~/ora_g1_bridge/g1_ora/config/g1_station.json'
   ```
3. 配套电脑跑只读检查：
   ```bash
   PYTHONPATH=Ora:. .venv/bin/python scripts/phase3a_check.py --hpu-url tcp://192.168.1.88:8780 --duration-s 2.0
   ```
   **通过条件**：打印 `wbc_ready=True (Track 1 AVAILABLE)` 且无异常报错。

### 2.3 Track 1 空中干跑（`dry_run` + `0.25x`，桌面清空！）
1. HPU 重启 Bridge（开启控制 + `--track track1`）：
   ```bash
   ssh hpu 'cd ~/ora_g1_bridge && LD_LIBRARY_PATH=/data/galbot/lib:${LD_LIBRARY_PATH:-} PYTHONPATH=~/ora_g1_bridge:/data/galbot/lib:${PYTHONPATH:-} python3 -m g1_ora.hpu_bridge.bridge_server --host 192.168.1.88 --port 8780 --enable-control --track track1 --config ~/ora_g1_bridge/g1_ora/config/g1_station.json'
   ```
2. 配套电脑启动站端（**务必先用 `--guardrail-mode dry_run --max-speed-scale 0.25`**）：
   ```bash
   PYTHONPATH=Ora:. .venv/bin/python scripts/run_g1_station.py \
     --station-adapter galbot_g1 \
     --hpu-url tcp://192.168.1.88:8780 \
     --enable-control \
     --track track1 \
     --guardrail-mode dry_run \
     --max-speed-scale 0.25 \
     --record-dir recordings
   ```
3. 确认启动日志无 `[g1-real][WARN]` 护栏不匹配告警；清空桌面，手持急停，发简单指令如 `"raise your left hand slightly"`。
4. **判定**：
   - **若触发 `wbc_torso_head_drift`（腿或头漂移 `> 0.03 rad`）**：立即停止 Track 1，查询 `galbot_sdk` 是否有官方锁腿参数；若无，**切回 `DATA_COLLECTION_MODE` + Track 2 作为主力轨**。
   - **若腿/头稳如磐石（零 drift 告警）**：切换到 `--guardrail-mode tabletop`，用**相同步长与相同的简单抓放任务**（在 HPU Bridge 同步传 `--max-tcp-step-m 0.05` 或保持两边一致）录制 1 次 Track 1 MCAP，并运行：
     ```bash
     .venv/bin/python scripts/analyze_mcap.py recordings/<track2>.mcap recordings/<track1>.mcap
     ```
     重点对比 `[Tracking & Motion Smoothness]` 中的 **速度 RMS / 加速度 RMS / 最大加速度** 以及实机肉眼观感，再决定主力轨。

---

## 3. 阶段三：更难、更长任务三阶梯实操手册

### 3.0 前置检查：`z_table_g1` 与 `--z-margin` 渐进标定
抓毛绒熊时 `z_margin = 0.04 m`（安全高度偏高）还能抓到，但抓矮积木、卡片或扁平零件时会悬空扑空。

1. **复核桌面高度**：用 `scripts/phase3a_check.py` 或卷尺核对当前 `leg_profile` 下 `base_link` 系桌面高度与 `g1_ora/config/g1_station.json` 中的 `z_table_g1`（目前 `0.75 m`），误差控制在 `< 10 mm`。
2. **双侧同步下探 `--z-margin`**（**必须同时传给 HPU Bridge 和 `run_g1_station.py`**，否则启动时会打印不匹配警告并以更严的一侧拦截）：
   - 初期毛绒/大物体：`--z-margin 0.040`
   - 常规积木/盒内分拣：`--z-margin 0.025`
   - 扁平/小零件抓取：`--z-margin 0.015`（最低不超过 `0.005`，必须空载先轻触核验）

示例（以 `z_margin=0.025` + Track 2 为例）：
```bash
# HPU 端
... python3 -m g1_ora.hpu_bridge.bridge_server --host 192.168.1.88 --port 8780 \
  --enable-control --track track2 --config ~/ora_g1_bridge/g1_ora/config/g1_station.json \
  --z-margin 0.025

# 配套电脑端
PYTHONPATH=Ora:. .venv/bin/python scripts/run_g1_station.py \
  --station-adapter galbot_g1 --hpu-url tcp://192.168.1.88:8780 \
  --enable-control --track track2 --guardrail-mode tabletop \
  --max-speed-scale 0.5 --z-margin 0.025 --record-dir recordings
```

---

### 阶梯 1（当前优先突破）：长程推理 + 多物体分拣/计数 + 中途文字打断

| 序号 | 推荐实验任务 | 桌面布置 | 参考英文 Prompt（贴合 Ora 强项） | 重点观察指标 |
|---|---|---|---|---|
| 1A | **定量入盒 (`count_into_box`)** | 3–4 个色块/小物体 + 1 个托盘 | `put exactly two red blocks into the tray and leave the rest on the table` | Reasoning 是否正确计数；是否在放完 2 个后主动停/确认 |
| 1B | **按颜色/属性分拣 (`sort_by_color`)** | 红/蓝/黄各 2 个物体 + 2 个浅盘 | `sort the blocks by color: put the warm-colored ones in the left tray and the cool-colored ones in the right tray` | 左右臂分工选择、连续 4–6 次抓放稳定性、上下文增长后 `server total_ms` 是否恶化 |
| 1C | **杂乱桌面按条件找物 (`clutter_pick`)** | 5–6 个大小不同物体部分遮挡 | `find the small yellow object behind the cup and place it in front of the tray` | Grounding `bbox_2d` 定位准确性；是否有主动移开遮挡物再抓取的思考链 |
| 1D | **中途文字打断改指令 (`mid_episode_interrupt`)** | 任意多物体桌面 | 开局：`put all blocks into the tray` → 执行到一半在 UI 聊天框打字：`stop and leave the green one on the left side of the table instead` | 打断后是否先重新思考、不重新回 Home、按新要求切换目标 |

**操作要点**：
- 多轮任务建议先将 `UI Playback Speed` 固定在阶段一验证最稳的值（如 `0.35x` 或 `0.40x`）。
- 连续跑 3–5 分钟注意观察右上角/日志里的上下文 token 余量；接近上限时 Ora 会自动慢速归位并弹窗提示 `Context limit reached`。
- 每局结束必跑 `scripts/analyze_mcap.py`，查看 `reasoning` 思考链条数、`underflow` 比例以及是否有长上下文导致的推理变慢。

---

### 阶梯 2：双臂协同与灵巧动作（阶梯 1 稳定后开启）
1. **双手交接递物（`tabletop_bimanual_handover`）**：
   - 默认 `min_inter_arm_dist = 0.08 m` 在交接时可能误触发 `inter_arm_collision`；
   - **仅在需要交接时**双侧同步传入 **`--min-inter-arm-dist 0.05`**（最低允许 `0.03 m`，全程手握 E-Stop）。
   - 参考 prompt：`pick up the plush toy with your left hand, pass it to your right hand, and set it down on the right side`
2. **一扶一放 / 开抽屉 / 倾倒 / 翻杯**：
   - 保持 `--z-margin 0.025–0.020`，先用 `0.25x–0.35x` 观察腕部旋转与夹爪接触力是否合适。
   - 若物体滑脱，检查 `g1_station.json` 中的 `track1_wbc.gripper_effort`（当前默认 `10.0`，HPU Bridge 上限 `10.0`）。

---

### 阶梯 3：高精度堆叠与扁平/小物体（阶梯 1/2 稳定后开启）
1. **保持原分辨率**（`960×540` + `2×640×360`），切勿使用低分辨率模式；
2. 将 `--z-margin` 逐步压至 `0.015–0.010 m`（必须先空载测试不擦桌）；
3. **堆叠释放阶段可临时在 UI 把速度降回 `0.30–0.35x`**，降低机械抖动与 `underflow`；
4. 参考 prompt：`stack the red block on top of the blue block in the center of the table, then place the green block on top`

---

## 4. 每次实验标准复盘闭环

```bash
# 1. 查看单次或多次实验的完整指标
.venv/bin/python scripts/analyze_mcap.py recordings/*.mcap

# 2. 导出 JSON 做前后对比
.venv/bin/python scripts/analyze_mcap.py --json recordings/<old>.mcap recordings/<new>.mcap > /tmp/compare.json
```

**晋级下一阶梯的 4 条核验标准**：
1. **`errors == 0` 且 `final_faults == 0`**（无护栏急停、无 HPU/PC 看门狗锁存）；
2. **实际生效倍速 ≈ UI 设定倍速**（无 `[WARNING] Silent speed cap`）；
3. **`underflow` 比例 `< 15%`**（若偏高则下调一档 Playback Speed 或排查隧道抖动）；
4. **连续 3 次任务成功率 ≥ 2/3** 且复盘 `reasoning` 逻辑正确，再进入更高阶梯。
