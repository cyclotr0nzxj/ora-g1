# Galbot G1 × amazon-far/Ora Phase 2 & Phase 3 技术架构与接口规格说明书

> **文档范围**：本文档定义在 **Galbot G1**（`hardware_version=2.2`, `firmware_version=GBS_1.18.2.0.rc68`, `galbot_sdk 1.10.0`）上复现 **amazon-far/Ora**（上游检出 `/home/galbot/文档/ora-g1/Ora`，commit `a5a61e6`）的 Phase 2（MuJoCo 闭环仿真）与 Phase 3（真机部署）精确系统拓扑、协议契约、视觉对齐、运动学映射、双轨控制与三阶段安全护栏。  
> **事实来源**：本文档全部接口签名、端口、张量形状、关节限位与外参均直接核验自：
> - Phase 0 实测报告：`docs/phase0_audit.md`
> - 上游 Ora 源码：`Ora/ora/playground/{server.py,station_server.py,presets.py,voice_worker.py}`、`Ora/ora/playground/stations/{abc_da.py,yam_real.py}`、`Ora/ora/data/robots.py`、`Ora/ora/robot/{protocol.py,controllers.py,cameras.py,poses.py,yamctl.py,yam_hardware.py}`、`Ora/ora/inference/streaming/server.py`、`Ora/serving/sglang/{serve.py,omni_yam/front.py,omni_yam/kinematics.py,omni_yam/data/mujoco/yam/yam_box_visual.xml}`
> - 本地 G1 运动学模型：`/home/galbot/galbot_ws/src/galbot_one_golf_description/{urdf/galbot_one_golf_fixed_base.urdf,mjcf/galbot_one_golf_fixed_base.xml}`
> - HPU/XCU 只读实测文件：`hpu:/data/galbot/lib/galbot_sdk/g1/__init__.pyi`、`hpu:/data/galbot/bin/galbot_sdk_examples/python/example5_execute_vla.py`、`hpu:/data/config/default/SingoriX/real/galbot_g1-v2.2/wbc/g1.yaml`、`hpu:/data/galbot/share/galbot/singorix_example/docs/singorix_g_series_config_reference_guide.md`、`xcu:/userdata/user_config/mode_service_config_default.toml`

---

## 1. 三端系统拓扑与精确端口/协议

由于 G1 HPU（Jetson AGX Orin 64GB，Ubuntu 20.04 / CUDA 11.4 / Python 3.8）无法运行 Ora 9B（CUDA 12.x+ / SGLang）与 `envs/voice`，而配套电脑（Ubuntu 24.04 / AMD Ryzen 7 255 / Python 3.12）无独立 NVIDIA GPU，系统锁定为 **HPU Bridge ↔ Companion PC ↔ Google Colab GPU** 三端协同架构；XCU 保持只读不改动系统文件。

### 1.1 系统拓扑图

```mermaid
flowchart LR
  subgraph G1["Galbot G1 本体内网 (192.168.100.0/24 & 192.168.1.0/24)"]
    XCU["XCU (galbot-xcu)<br/>192.168.1.66 / 192.168.100.66<br/>singorix_wbcs_main (只读)<br/>DATA_COLLECTION_MODE / WORKING_MODE"]
    HPU["HPU Bridge (galbot-echo)<br/>192.168.1.88 (eth1 1Gbps)<br/>Python 3.8 + galbot_sdk 1.10.0<br/>拟定监听 :8780 (WS/MsgPack)"]
    XCU <-->|"内部千兆网 eth0↔eth1<br/>SingoriX 中间件"| HPU
  end

  subgraph PC["Companion PC (192.168.1.99 enp2s0 / 192.168.1.123 wlp4s0)"]
    ADAPTER["Station Server (Python 3.12 .venv)<br/>127.0.0.1:8790 (WS/MsgPack)<br/>可选 viser 3D 视图 :8791<br/>galbot_g1_sim / galbot_g1<br/>本地 7-DoF IK + 鱼眼去畸变 + 安全护栏"]
    UI["Ora Playground Web UI<br/>Ora/ora/playground/server.py<br/>127.0.0.1:8770 (HTTP + WS)<br/>scripts/run_companion_playground.sh"]
    BROWSER["本地浏览器<br/>http://127.0.0.1:8770<br/>相机预览 / 3D 视图 / 麦克风收音 / 播音"]
    ADAPTER <-->|"ws://127.0.0.1:8790<br/>MsgPack WebSocket"| UI
    UI <-->|"HTTP / WS (/ws, /station, /voice, /view)"| BROWSER
  end

  subgraph COLAB["Google Colab GPU (A100 BF16 首选 / L4 FP8 备选 / 规避 T4)"]
    POLICY["Ora 9B Policy Server<br/>SGLang + omni_yam.front<br/>127.0.0.1:18371 (HTTP + WS MsgPack)<br/>内部引擎 :18372+"]
    VOICE["Ora Voice Worker<br/>ora/playground/voice_worker.py<br/>127.0.0.1:8779 (WS JSON+Binary)<br/>faster-whisper + Kokoro-82M (~2.5GB)"]
    CF1["cloudflared Quick Tunnel #1<br/>https/wss://*.trycloudflare.com"]
    CF2["cloudflared Quick Tunnel #2<br/>https/wss://*.trycloudflare.com"]
    POLICY --- CF1
    VOICE --- CF2
  end

  HPU <-->|"1000 Mbps 有线直连 (~51 Mbps 视觉)<br/>ws://192.168.1.88:8780"| ADAPTER
  UI <-->|"WSS + HTTPS GET /health<br/>(--model wss://...)"| CF1
  UI <-->|"WSS (/voice 透传)<br/>(--voice wss://...)"| CF2
```

### 1.2 节点端口、协议与健康检查明细

| 节点 | 服务/进程 | 监听地址与端口 | 实际传输协议 | 健康检查 / 就绪标志 | 备注 |
|---|---|---|---|---|---|
| **G1 XCU** | `singorix_wbcs_main` 等系统服务 | `192.168.1.66` / `192.168.100.66` | SingoriX 内部总线 | 只读巡检，不改动文件 | `/userdata/user_config/mode_service_config_default.toml` 默认 `DATA_COLLECTION_MODE`（不含 `service_motion_plan`）；切 `WORKING_MODE` 启用 MPS |
| **G1 HPU** | `hpu_bridge.py`（Phase 3 新建，Python 3.8） | `192.168.1.88:8780`（仅绑有线口 `eth1`） | **WebSocket + MsgPack 二进制帧** | 自定义 `{"op":"ping"}` + 硬件心跳 `<=150 ms` | 启动前须停掉冲突的后台 `/home/galbot/galbot-camera-shots/robot_server.py --port 8092`；三路 JPEG @ 30 FPS 带宽 ~51 Mbps（约千兆口 5%） |
| **Companion PC** | G1 Station Server（`run_g1_station.py` 复用 `Ora/ora/playground/station_server.py`） | `127.0.0.1:8790`（可选 `viser` `:8791`） | **WebSocket + MsgPack 二进制帧** | stdout 打印 `STATION_READY` | 承载 `galbot_g1_sim`（Phase 2）或 `galbot_g1`（Phase 3），运行在 `/home/galbot/文档/ora-g1/.venv`（Python 3.12 CPU-only） |
| **Companion PC** | Ora Playground Web UI（`Ora/ora/playground/server.py`） | `127.0.0.1:8770` | **HTTP/1.1 + WebSocket** | `GET /` → `200`，`GET /api/config` → `200`，stdout `AGENT_UI_READY` | 路由：`/`、`/api/config`、`/api/health`、`/api/link`、`/ws`、`/station`、`/voice`、`/tools`、`/view/<port>/`；通过 `scripts/run_companion_playground.sh` 启动 |
| **Google Colab** | Ora 9B Policy Server（`serving/sglang/cluster.sh` + `omni_yam.front`） | `127.0.0.1:18371`（后端 SGLang 引擎 `:18372..` + Unix socket） | **同端口 HTTP/1.1 + WebSocket（二进制 MsgPack v6）** | HTTP `GET /health` → `200 "ok\n"`；WS 建连首包推 `server_hello`；stdout `engines ready` | 另有 `GET /video-estimate` 与 `GET/POST /image_encoding`；与 `cloudflared` HTTPS/WSS 隧道原生兼容（无需原始 TCP 隧道） |
| **Google Colab** | Ora Voice Worker（`ora/playground/voice_worker.py`） | `127.0.0.1:8779` | **纯 WebSocket**（JSON 文本帧 + 二进制音频帧，**无 HTTP `/health`**） | WS 建连首包推 `{"type":"hello", ...}`；支持 `{"op":"stats"}`；stdout `VOICE_READY` | `faster-whisper large-v3-turbo` + `Kokoro-82M`（~2.5 GB VRAM）；音频输入 webm/opus 500 ms 分片，输出 PCM16 mono 24 kHz WAV；兼容 `cloudflared` WSS 隧道 |

### 1.3 跨公网隧道 RTT 与播放速率约束

- 根据 `Ora/docs/real-alignment.md` 与 `Ora/ora/playground/static/protocol.js:42`，Ora 单块动作包含 `replan_stride = 5` 步，在 `30 Hz`（`CONTROL_DT = 1/30 s = 33.33 ms`）下执行周期为 `166.7 ms`，流水线模式下留给后继块到达的窗口为 `4 × 33.33 = 133.3 ms`（`speed = 1.0`）。
- 当通过 Google Colab + `cloudflared` 隧道访问时，若往返总时延 `RTT + 模型推理时间 > 133 ms`，连续 3 个网络迟到块会触发 Playground 自动暂停并提示降速。
- **工程配置**：经 Colab 远程联调时，在 Playground UI `Settings → Control` 中将 `speed` 调至 **`0.25–0.5`**（`speed=0.5` 时单步 `66.7 ms`、后继块预算 `266.7 ms`；`speed=0.25` 时单步 `133.3 ms`、后继块预算 `533.3 ms`）。`station_server.py:420,539` 允许的合法范围为 `0.25 <= speed <= 1.0`。

---

## 2. Ora `--station-adapter` 精确契约与无侵入注册方案

### 2.1 `StationAdapter` 协议与核心/扩展方法（`Ora/ora/playground/station_server.py`）

`StationServer`（`station_server.py:99-125, 217-620`）通过 `StationAdapter(Protocol)` 驱动任意仿真或真机站点。所有必填与推荐扩展接口如下：

```python
class StationAdapter(Protocol):
    name: str  # 站点显示名，如 "Galbot G1 Sim (MuJoCo)" / "Galbot G1 Real"

    def describe(self) -> dict: ...
    def capture(self) -> dict: ...
    def execute(
        self,
        actions: np.ndarray,
        anchor: np.ndarray | None,
        on_tick: Callable[[], None],
        speed: float = 1.0,
        on_start: Callable[[], None] | None = None,
    ) -> dict | None: ...
    def views(self) -> list[np.ndarray]: ...
    def joints(self) -> np.ndarray: ...
    def reset(self, seed: int | None, task: str | None, variant: str | None = None) -> dict: ...
    def close(self) -> None: ...
```

**各方法与扩展钩子精确语义**：

| 方法 / 属性 | 必须/可选 | 输入与返回值精确约定 | 源码依据 |
|---|---|---|---|
| `describe() -> dict` | **必须** | 返回 `station_hello` 元数据：`task`、`prompt`、`seed`、`state_dim: 20`、`gripper: "linear"`、`shapes: [(540,960,3), (360,640,3), (360,640,3)]`、`preset: "real"`、`presets: {"real": PRESETS["real"]}`、`sim_clock: "realtime"`（或仿真 `"lockstep"`）、`catalog`、`camera_pipeline`、`camera_presets`；真机额外提供 `hardware_lease: True`、`hardware_status`、`fault`、`home: "home pose"`；3D 视图可选 `view`、`view_port` | `station_server.py:217-230`、`yam_real.py:855-872` |
| `capture() -> dict` | **必须** | 返回 `{"images": [img_top, img_l, img_r], "state": float32[20], "q": float32[14], "metrics": dict?, "prompt": str?}`；`capture()` 时刻的 `state` 同时锁存为下一个 chunk 的不可变 `anchor20` | `station_server.py:107-108, 503-512`、`yam_real.py:643-659` |
| `execute(...)` | **必须** | 阻塞执行单个 `(5, 20)` chunk，每步回调 `on_tick(metrics)`；若签名含 `on_start`，`station_server` 在 `station_hello` 广播 `pipeline=True` | `station_server.py:110-113, 225, 534-559` |
| `submit(actions, speed, lookahead) -> Job` + `capture_started(job, jpeg_fn) -> Future` | **推荐（真机/实时仿真）** | 当适配器实现 `submit` 时，`station_server.py:295` 自动走 `_execute_streamed()`：当前 chunk 仍在插值播放时提前规划并排队下一 chunk（FOH 无缝拼接），在块首（`row == 0`）触发 `job.started` 完成相位锁定取帧 | `station_server.py:295-300, 414-478`、`yam_real.py:594-671` |
| `views() -> list[np.ndarray]` | **必须** | 返回 3 路实时预览 RGB `uint8` 图像（供 UI 相机卡片显示） | `station_server.py:115, 202-215` |
| `joints() -> np.ndarray` | **必须** | 返回 `float32[14]` 兼容关节向量（详见 §2.3） | `station_server.py:118, 204` |
| `reset(seed, task, variant)` | **必须** | 仿真重置场景并回到 Home；真机丢弃未执行队列、保持当前臂姿并张开双爪，返回 `describe()` | `station_server.py:590-598`、`yam_real.py:747-761` |
| `home(on_tick, speed, relax=False, if_away=False)` / `zero(...)` | **强烈推荐** | 慢速平滑斜坡（`>= 3 s`）回工作初始位姿 / 零位并张开双爪；UI 的 Home / Zero Joint 按钮与新对话自动归位依赖此接口 | `station_server.py:226, 560-567`、`yam_real.py:696-740` |
| `set_gravity(on)` / `hardware()` / `fault_state()` / `fault_version` / `resume()` / `settle()` | **真机必须** | 接入 UI 的故障弹窗（`fault` 推送）、Resume 按钮与断连保护（`station_server.py:315` 在浏览器断开时自动调用 `set_gravity(True)`，G1 上映射为停止流控并进入安全 Hold/保持模式） | `station_server.py:251-265, 315-316, 599-609, 773-774` |
| `set_cameras(preset, cameras)` / `frames()` / `set_preset(name, sim_clock)` / `drain()` | 可选 | 分别支持 UI `Settings → Cameras` 实时调裁剪、`frames` 原图预览、Preset 切换与 lockstep 队列排空 | `station_server.py:570-585, 616-619` |

### 2.2 相机键名、形状、数据类型与色彩空间契约

依据 `Ora/ora/playground/station_server.py:96`、`Ora/ora/playground/presets.py:15-26`、`Ora/ora/robot/protocol.py:102`、`Ora/ora/playground/static/station.js:20-28`：

| 索引 | Ora 协议相机键 (`CAMERA_KEYS`) | 逻辑名称 | `PRESETS["real"]` 目标 `(H, W, C)` | 内存格式 & 色彩顺序 | 线上传输格式 | Grounding 坐标 |
|---|---|---|---|---|---|---|
| `0` | `base_0_rgb` | `top` | `(540, 960, 3)`（宽 960 × 高 540） | `np.ndarray`, `dtype=np.uint8`, **RGB** | JPEG (`JPEG_QUALITY = 85`) | `[0..1000]` 归一化 |
| `1` | `left_wrist_0_rgb` | `left_wrist` | `(360, 640, 3)`（宽 640 × 高 360） | `np.ndarray`, `dtype=np.uint8`, **RGB** | JPEG (`JPEG_QUALITY = 85`) | `[0..1000]` 归一化 |
| `2` | `right_wrist_0_rgb` | `right_wrist` | `(360, 640, 3)`（宽 640 × 高 360） | `np.ndarray`, `dtype=np.uint8`, **RGB** | JPEG (`JPEG_QUALITY = 85`) | `[0..1000]` 归一化 |

> **关键细节**：
> 1. OpenCV（`cv2.imdecode` / `cv2.remap`）默认使用 **BGR**，而 Ora 内部（`ObservationFrame`、`encode_jpeg_rgb`、`station_server._jpeg`）全部要求 **RGB**！适配器在送出 `capture()["images"]` 与 `views()` 之前**必须确保完成 `BGR → RGB` 转换**，否则视觉输入红蓝反转会导致策略崩溃。
> 2. `PRESETS["real"]` 默认解码超参（`presets.py:7,21-26`）：`text_temperature=0.1, text_top_k=10, action_temperature=0.6, action_top_k=25`，`sim_clock="realtime"`，`repeat_reasoning_observation=True`。

### 2.3 本体感知 `state` 与动作块 `actions` 精确格式

依据 `Ora/ora/data/robots.py:180-245`、`Ora/ora/utils/math_utils.py:48-88`、`Ora/ora/robot/controllers.py:90-205`、`Ora/serving/sglang/omni_yam/act_server.py:31`：

- **Embodiment ID**：`xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor`
- **本体感知 `state`**：`np.ndarray`，`dtype=np.float32`，`shape=(20,)`（`StateSpace.ABS_EEF_ROT6D`，YAM 世界系下绝对实测末端位姿）：
  ```text
  idx  0..2  : L_pos   (x, y, z) [m]
  idx  3..8  : L_rot6d [R[0,0], R[1,0], R[2,0], R[0,1], R[1,1], R[2,1]]  (旋转矩阵第 0 列 + 第 1 列，Zhou et al. 2019)
  idx  9     : L_grip  ∈ [0.0, 1.0]  (0.0 = 完全张开 open, 1.0 = 完全闭合 closed)
  idx 10..12 : R_pos   (x, y, z) [m]
  idx 13..18 : R_rot6d [R[0,0], R[1,0], R[2,0], R[0,1], R[1,1], R[2,1]]
  idx 19     : R_grip  ∈ [0.0, 1.0]  (0.0 = 完全张开 open, 1.0 = 完全闭合 closed)
  ```
- **动作块 `actions`**：`np.ndarray`，`dtype=np.float32`，`shape=(5, 20)`（`ActionSpace.REL_EEF_ROT6D`）：
  - **块长（Chunk Size / Horizon）**：`HORIZON = 5` 行，`replan_stride = 5` 行。
  - **控制频率**：`30 Hz`（`CONTROL_DT = 1/30 s = 33.33 ms`，1 个 chunk 对应 `166.7 ms` 轨迹）。
  - **每行 20D 布局**：`[L_dpos(3), L_drot6d(6), L_grip_abs(1), R_dpos(3), R_drot6d(6), R_grip_abs(1)]`。
  - **锚定解码规则**（**全部 5 行均相对于观测时刻的不可变 `anchor`，绝不可逐步累乘**；`controllers.py:188-199`）：
    - 位置（世界系平移增量）：$\mathbf{p}_{\text{goal}}^{(k)} = \mathbf{p}_{\text{anchor}} + \Delta \mathbf{p}^{(k)}$
    - 姿态（世界系**左乘**增量旋转）：$\mathbf{R}_{\text{goal}}^{(k)} = \text{rot6d\_to\_mat}(\Delta \mathbf{r}_{6\text{d}}^{(k)}) \cdot \mathbf{R}_{\text{anchor}}$（Gram-Schmidt 正交化）
    - 夹爪（绝对目标）：$g_{\text{goal}}^{(k)} = \text{clip}(a_{\text{grip}}^{(k)}, 0.0, 1.0)$（`0 = open, 1 = closed`）
  - **单臂静止判定**（`controllers.py:90-142`、`kinematics.py:11-12`）：若某条臂在 5 行中的两两最大平移跨度 $\le 0.002\text{ m}$ 且最大 $SO(3)$ 测地线角跨度 $\le 1.0^\circ$（且另一臂在运动），标记该臂静止并在 FOH 播放时原地锁定以消除高频微抖。
- **关于 `q`（`float32[14]`）与 G1 7-DoF 双臂（16D）的兼容约定**：
  - 上游 `station_server.py:9,50,108` 与 `recording.py`（58-float 环形缓冲）按 YAM 约定使用 `q: float32[14]`（左 6 臂+1 爪 + 右 6 臂+1 爪）。
  - 为不破坏上游代码，`galbot_g1_sim` 与 `galbot_g1` 的 `joints()` 返回 14D 兼容向量：`[L_j1..L_j6, g_L, R_j1..R_j6, g_R]`（或将 `q[6], q[13]` 严格保持为 `[0, 1]` 归一化夹爪）；同时适配器内部全流程（7-DoF IK、FOH 播放、MuJoCo 3D 视图 `view_frame`/`viser_view`、本地安全日志）均使用完整的 **16D 主动关节向量**（`left_arm_joint1..7`, `left_gripper`, `right_arm_joint1..7`, `right_gripper`）及锁定的 7D 躯干/头部关节（`leg_joint1..5`, `head_joint1..2`）。

### 2.4 不修改上游 `Ora/` 的干净注册与启动机制

源码核验发现两处上游硬编码限制：
1. `Ora/ora/playground/station_server.py:752-758` 的 `load_adapter(name, args)` 仅从 `Ora/ora/playground/stations/<name>.py` 按文件路径动态加载 `module.make(args)`；
2. `Ora/scripts/playground.sh:121` 硬编码校验 `[[ $ADAPTER =~ ^(abc_da|yam_real)$ ]]`。

为严格保持 `/home/galbot/文档/ora-g1/Ora` 仓库**零修改**（`git status --short` 保持完全干净），采用**外部注册 + 组合复用 `StationServer`** 架构：

```text
/home/galbot/文档/ora-g1/
├── Ora/                                  # 干净上游仓库（绝不编辑已追踪文件）
├── g1_ora/                               # Phase 2 & 3 自研包（项目外层）
│   ├── adapters/
│   │   ├── registry.py                   # ADAPTERS = {"galbot_g1_sim": ..., "galbot_g1": ...}
│   │   ├── galbot_g1_sim.py              # Phase 2 MuJoCo 适配器（实现 StationAdapter + submit）
│   │   └── galbot_g1.py                  # Phase 3 真机适配器（连接 HPU Bridge :8780）
│   ├── kinematics/
│   │   ├── frame_align.py                # YAM <-> G1 基座/TCP/Mount 坐标变换与夹爪映射
│   │   └── ik_7dof.py                    # 7-DoF Mink+DAQP / DLS IK + 零空间正则 + FOH 插值
│   ├── vision/
│   │   └── camera_align.py               # HEAD_LEFT_CAMERA 鱼眼去畸变+虚拟俯仰 & D405 校验
│   ├── safety/
│   │   └── guardrails.py                 # Z 地板 / 躯干 BBox / 单步限幅 / 看门狗状态机
│   └── hpu_bridge/
│       └── bridge_server.py              # 部署到 HPU (Python 3.8 + galbot_sdk 1.10.0)
└── scripts/
    ├── run_companion_playground.sh       # 已就绪：启动 Ora Playground Web UI (:8770)
    └── run_g1_station.py                 # Phase 2/3 入口：按 --station-adapter 注册并运行 StationServer
```

- **启动串联方式**：
  1. 站端启动：`PYTHONPATH=Ora:. .venv/bin/python scripts/run_g1_station.py --station-adapter galbot_g1_sim --host 127.0.0.1 --port 8790 --view-port 8791`（Phase 3 切换为 `--station-adapter galbot_g1 --hpu-url ws://192.168.1.88:8780 --track track2`）。`run_g1_station.py` 直接 `from ora.playground.station_server import StationServer`，实例化适配器后启动与上游完全一致的 MsgPack WebSocket 服务并打印 `STATION_READY`。
  2. UI 启动：`./scripts/run_companion_playground.sh --station ws://127.0.0.1:8790 --view-port 8791 --model wss://<colab-policy> --voice wss://<colab-voice>`。

---

## 3. 三路相机对齐技术规格

### 3.1 `HEAD_LEFT_CAMERA` 鱼眼去畸变 + 虚拟俯仰 + 16:9 对齐（`1280×992 → 960×540`）

- **Phase 0 实测参数**（`docs/phase0_audit.md` §4）：
  - 传感器：`SensorType.HEAD_LEFT_CAMERA`，模型 `s56-fisheye`（`kannala_brandt` 等距鱼眼），分辨率 `W = 1280, H = 992`，持久流模式 `once=False` 下稳定 `30.0 FPS`，单帧 JPEG ~112 KB。
  - 实测内参矩阵与畸变系数：
    $$K = \begin{bmatrix} 486.25 & 0 & 652.13 \\ 0 & 486.26 & 480.43 \\ 0 & 0 & 1 \end{bmatrix}, \qquad D = [0.2353,\; -0.0098,\; -0.1236,\; 0.0452]$$
  - 实测外参（`base_link ← cam_optical`）：`pos = [0.1794, 0.0276, 1.0658]`，`quat_xyzw = [0.5126, -0.5124, 0.488, -0.4864]`。将其旋转矩阵展开可得光轴方向 $\mathbf{z}_{\text{opt}} = [0.9987, -0.0014, -0.0506]^T$，对应自然零位俯仰角仅 **$-2.9^\circ$**。
- **与 YAM 顶部相机几何基准对比**（`Ora/serving/sglang/omni_yam/data/mujoco/yam/yam_box_visual.xml:88-93`）：
  - YAM 顶部 D405 位于 `[0.086, 0.0, 1.7043]`，光轴俯仰 **$-60.0^\circ$**（`fwd = [0.5, 0, -0.866]`），原生 `1280×720` 下 `fovy = 58.0°`（`fy = 649.46 px`）。
  - `PRESETS["real"]` 对其执行 `crop = [160, 180, 960, 540]`（宽、高均取 3/4），裁剪后进入 Ora 模型的精确有效视场为：**`HFOV = 72.93°`, `VFOV = 45.15°`**，对应 `960×540` 针孔等效焦距 **`f_target = 649.46 px`**（光心 `(480, 270)`）。
- **单次查表融合去畸变 + 虚拟俯仰 + 16:9 输出方案（推荐主方案）**：
  利用 `s56-fisheye` 超广角余量，在初始化阶段一次性调用 `cv2.fisheye.initUndistortRectifyMap`，将 **去畸变 + 绕光轴 X 轴虚拟下倾 $\alpha$ + 16:9 裁剪/缩放到 `960×540`** 合并为单组定点映射表 `(map1, map2)`：

```python
import cv2
import numpy as np

K = np.array([[486.25, 0.0, 652.13],
              [0.0, 486.26, 480.43],
              [0.0, 0.0, 1.0]], dtype=np.float64)
D = np.array([0.2353, -0.0098, -0.1236, 0.0452], dtype=np.float64)

def build_head_rectify_maps(
    f_new: float = 649.46,       # 649.46 px 精确对齐 YAM 960x540 FOV (72.9°x45.1°)；可调范围 550..649.46
    tilt_down_deg: float = 25.0, # 虚拟向下俯仰角 α ∈ [0°, 30°]（结合物理 head_joint2 俯仰）
    out_size: tuple[int, int] = (960, 540),
):
    a = np.deg2rad(tilt_down_deg)
    # 相机光学坐标系 (+X 右, +Y 下, +Z 前)：
    # OpenCV 映射 p_raw ∝ R_rect^T @ K_new^{-1} @ p_rect；取 R_x(+a) 使虚拟光轴 [0,0,1] 映射到原图下倾射线 [0,+sin a,+cos a]
    R_rect = np.array([[1.0,  0.0,        0.0],
                       [0.0,  np.cos(a), -np.sin(a)],
                       [0.0,  np.sin(a),  np.cos(a)]], dtype=np.float64)
    w, h = out_size
    K_new = np.array([[f_new, 0.0, w * 0.5],
                      [0.0, f_new, h * 0.5],
                      [0.0,   0.0,     1.0]], dtype=np.float64)
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K, D, R_rect, K_new, (w, h), cv2.CV_16SC2
    )
    return map1, map2

# 运行期每帧处理（输入 BGR uint8 1280x992 -> 输出 RGB uint8 540x960，CPU ~1.5 ms）：
# rect_bgr = cv2.remap(raw_bgr, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
# top_rgb = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2RGB)
```

- **OpenCV 实测像素覆盖率与黑边边界表**（基于 `.venv` `cv2.fisheye.initUndistortRectifyMap` 在上述实测 `K/D` 上直接跑出）：

| `f_new` (px @ 960×540) | 等效 `HFOV × VFOV` | 虚拟下倾角 `tilt_down_deg` | 源像素覆盖范围 `u` (`0..1279`) | 源像素覆盖范围 `v` (`0..991`) | 有效像素占比（零黑边判定） |
|---|---|---|---|---|---|
| `486.25` | `89.3° × 58.1°` | `20.0°` | `[206.0, 1097.7]` | `[403.2, 950.4]` | **100.00%**（零黑边） |
| `486.25` | `89.3° × 58.1°` | `25.0°` | `[196.7, 1107.0]` | `[446.1, 1003.7]` | 99.46%（底边微黑） |
| `550.00` | `82.2° × 52.3°` | `25.0°` | `[233.1, 1070.6]` | `[470.7, 973.1]` | **100.00%**（零黑边，宽视野备选） |
| **`649.46`（对齐 YAM）** | **`72.9° × 45.1°`** | **`25.0°`** | `[281.5, 1022.2]` | `[499.9, 934.8]` | **100.00%**（零黑边，**推荐默认**） |
| **`649.46`（对齐 YAM）** | **`72.9° × 45.1°`** | **`30.0°`** | `[271.7, 1032.0]` | `[540.2, 988.3]` | **100.00%**（零黑边，最大无裁切下倾） |
| `649.46` | `72.9° × 45.1°` | `32.0°` | `[267.8, 1035.9]` | `[556.4, 1009.4]` | 98.62%（底边超界） |

> **备选两步方案（仅作对照）**：若 `R_rect = I` 先在 `1280×992` 去畸变再按 `16:9` 裁出 `1280×720` 并 `INTER_AREA` 缩至 `960×540`，则等效焦距降至 `486.25 × 0.75 = 364.69 px`（`HFOV = 105.5°`, `VFOV = 73.0°`），畸变拉宽明显且物体在画面中远小于 YAM 分布；因此**强烈采用上表 `f_new = 550..649.46` 的一步重映射方案**。

### 3.2 双腕部 D405 相机对齐与旋转核验（`640×360`）

- **原生匹配**：`LEFT_ARM_CAMERA` 与 `RIGHT_ARM_CAMERA` 为 Intel RealSense D405（`Inverse Brown Conrady`），实测原生输出 `640×360 @ 30.0 FPS`，与 Ora `PRESETS["real"]` 的 `(360, 640, 3)` **1:1 像素对齐**，无需裁切与缩放，只需 `JPEG → RGB uint8`。
- **安装几何对比**（通过 MuJoCo 对比 `yam_box_visual.xml` 与 `galbot_one_golf_fixed_base.xml`）：
  - YAM 腕部 D405 位于 `grasp_site` 坐标 `[+0.0017, -0.095, -0.0727]`（背侧 `-Y`、后方 `-Z`），镜头朝向指尖方向并略向下斜视。
  - G1 腕部 D405（`left_wrist_camera_link` / `right_wrist_camera_link`，挂于 `arm_link7` 的 `arm_wrist_camera_stand`，`pos=(-0.0822, 0, -0.06842)`, `rpy=(0, 1.4808, π)`）折算到对齐后的虚拟 `yam_grasp` 坐标系下位于 `[0.0, -0.0684, -0.1735]`（**同为背侧 `-Y`、后方 `-Z`**），相机基座 `+Z` 轴在虚拟 `yam_grasp` 系下为 `[0, 0.090, 0.996]`（沿指尖方向仅偏转 `5.2°`，视野与 YAM 高度相似，仅退后约 `10 cm`，能更完整地看到两指与待抓物）。
- **Phase 3 必做旋转与镜像核验清单**：
  - 由于 RealSense D405 物理壳体倒装或相机驱动旋转配置可能引入 `180°` 翻转，适配器必须暴露 `wrist_rotate_deg = {"left": 0, "right": 0}`（支持 `0 / 90 / 180 / 270`）。
  - 在 Phase 3 阶段 2 只读联调时，在 Playground UI 核验两路腕部画面必须同时满足：
    1. **夹爪指尖位于画面下方/中下方**，且两指开合方向呈**水平左右对称**；
    2. 在夹爪**左侧**放入醒目标记物时，标记物出现在腕部画面**左侧**（排除 180° 倒置或左右镜像）；
    3. 颜色通道正常（确认无 BGR/RGB 反转）。

### 3.3 头部俯仰角标定方案（Head Pitch Calibration Plan）

- **硬件行程限制**：`galbot_one_golf_fixed_base.urdf` 中 `head_joint1`（yaw）范围 `[-1.5208, +1.5208] rad`、`head_joint2`（pitch）范围 `[-0.2143461, +0.4935988] rad`（`-12.3° .. +28.3°`）。经 MuJoCo 正运动学核验，**`head_joint2 > 0` 为低头下倾**（`+0.49 rad` 时 `head_link2 +X` 俯角 `-28.1°`）。
- **物理+虚拟联合标定流程**：
  1. **固定躯干与腿姿**：将 `leg_joint1..5` 移至稳定桌面工作站姿并锁定（例如官方 WBC `galbot_g1-v2.2/wbc/g1.yaml` 的 `init_q` 腿部 `[0.25, 0.65, 0.40, 0.0, 0.0]` 或适配桌面高度 `0.75–0.80 m` 的站姿），记录此姿态下 `base_link` 系中桌面高度 $z_{\text{table,g1}}$。
  2. **设置头部物理锁角**：锁定 `head_joint1 = 0.0 rad`；将 `head_joint2` 设至 **`+0.42 .. +0.47 rad`**（物理低头 `-24° .. -27°`），叠加相机安装俯角 `-2.9°`，获得 `-27° .. -30°` 物理俯角。
  3. **联合标定虚拟下倾与焦距**：在 `build_head_rectify_maps(f_new, tilt_down_deg)` 中从默认 `(f_new=649.46, tilt_down_deg=25.0)` 起步（总等效俯角约 `-52° .. -55°`，最大可调至 `tilt_down_deg=30.0` 达到 `-57° .. -60°` 精确对齐 YAM），通过 `get_sensor_extrinsic(HEAD_LEFT_CAMERA, "base_link")` 读取实时外参并将桌面四角标定点（`x ∈ [0.35, 0.75], y ∈ [-0.35, +0.35]`）反投影到 `960×540` 画面：
     - 验收标准：工作桌面主体占据画面中下部 `60%–75%` 面积，双爪 Home 位置完整入镜且位于画面左右下三分之一处，无任何黑边畸变伪影。
  4. **固化配置**：将标定后的 `(leg_q_fixed, head_joint1, head_joint2, f_new, tilt_down_deg, z_table_g1)` 写入站端配置文件 `g1_ora/config/g1_station.yaml`，每次上线前只读校验当前关节与配置偏差 `< 0.02 rad`。

---

## 4. 运动学、坐标系映射与双轨控制规格

### 4.1 Galbot G1 模型关节清单、限位与末端帧链

以下全部参数直接提取并核验自 `/home/galbot/galbot_ws/src/galbot_one_golf_description/urdf/galbot_one_golf_fixed_base.urdf` 与 `mjcf/galbot_one_golf_fixed_base.xml`（MuJoCo 实测 `nq=33, nv=33, nu=23`）：

| 分组 (`G1JointGroup`) | URDF / MJCF 关节名 | 位置下限 (rad) | 位置上限 (rad) | URDF 限速 (rad/s) | URDF 限矩 (N·m) | Ora 闭环角色 |
|---|---|---|---|---|---|---|
| `leg` (5) | `leg_joint1` | `0.0000` | `0.9374` | `1.0` | `169` | **锁定**（开机站姿后禁止下发） |
| | `leg_joint2` | `0.0000` | `2.5847` | `1.0` | `169` | **锁定** |
| | `leg_joint3` | `0.0000` | `2.3262` | `1.0` | `84` | **锁定** |
| | `leg_joint4` | `-1.5906` | `+1.5906` | `1.0` | `30` | **锁定** |
| | `leg_joint5` | `-0.1645` | `+0.1645` | `1.0` | `30` | **锁定** |
| `head` (2) | `head_joint1` | `-1.5208` | `+1.5208` | `1.5` | `4` | **锁定**（`0.0 rad`） |
| | `head_joint2` | `-0.2143461` | `+0.4935988` | `1.5` | `4` | **锁定**（标定俯仰 `+0.42..+0.47 rad`） |
| `left_arm` (7) | `left_arm_joint1` | `-3.00432619` | `+3.00432619` | `1.5` | `60` | **主动 7-DoF 控制** |
| | `left_arm_joint2` | `-1.608062789` | `+1.608062789` | `1.5` | `60` | **主动 7-DoF 控制** |
| | `left_arm_joint3` | `-2.916972222` | `+2.916972222` | `1.5` | `30` | **主动 7-DoF 控制** |
| | `left_arm_joint4` | `-2.567993878` | `+1.869862177` | `1.5` | `30` | **主动 7-DoF 控制**（IK 软上限 `-0.25` 防直肘奇异） |
| | `left_arm_joint5` | `-2.916972222` | `+2.916972222` | `1.5` | `10` | **主动 7-DoF 控制** |
| | `left_arm_joint6` | `-0.822664626` | `+0.735398163` | `1.5` | `10` | **主动 7-DoF 控制** |
| | `left_arm_joint7` | `-1.538202778` | `+1.538202778` | `1.5` | `10` | **主动 7-DoF 控制** |
| `right_arm` (7) | `right_arm_joint1` | `-3.00432619` | `+3.00432619` | `1.5` | `60` | **主动 7-DoF 控制** |
| | `right_arm_joint2` | `-1.608062789` | `+1.608062789` | `1.5` | `60` | **主动 7-DoF 控制** |
| | `right_arm_joint3` | `-2.916972222` | `+2.916972222` | `1.5` | `30` | **主动 7-DoF 控制** |
| | `right_arm_joint4` | `-1.869862177` | `+2.567993878` | `1.5` | `30` | **主动 7-DoF 控制**（IK 软下限 `+0.25` 防直肘奇异） |
| | `right_arm_joint5` | `-2.916972222` | `+2.916972222` | `1.5` | `10` | **主动 7-DoF 控制** |
| | `right_arm_joint6` | `-0.735398163` | `+0.822664626` | `1.5` | `10` | **主动 7-DoF 控制** |
| | `right_arm_joint7` | `-1.538202778` | `+1.538202778` | `1.5` | `10` | **主动 7-DoF 控制** |
| `left_gripper` / `right_gripper` | URDF/MJCF: `left_gripper_joint` / `right_gripper_joint`（各带 5 个 `<equality>` 联动副关节）<br/>SDK: `left_gripper_joint1` / `right_gripper_joint1` | URDF: `0.0` rad<br/>SDK: `0.0` m | URDF: `1.703` rad<br/>SDK: `0.12` m（保守 `0.085` m） | URDF: `0.5`<br/>SDK: `<=0.2 m/s` | URDF: `50`<br/>SDK: `<=100`（保守 `10`） | **主动 1-DoF 夹爪控制**（注意 URDF 单位为 rad、SDK 单位为开口宽度 m！） |
| `chassis` | 固定底盘（`galbot_one_golf_fixed_base` 无自由基座） | — | — | — | — | **全程禁用**（严禁下发 `chassis_twist_ctrl`） |

> **关键几何与命名细节**：
> 1. **左右臂限位镜像不对称**：`left_arm_joint4` 与 `right_arm_joint4`、`left_arm_joint6` 与 `right_arm_joint6` 上下限互为相反数，IK 限位与限幅必须逐关节严格从 URDF/MJCF 读取，切勿共用同一数组。
> 2. **臂段长度与末端帧链**（左右对称）：
>    - 肩安装位相对 `torso_base_link` 为 `(±0.20843, 0.172, 0)`（两肩间距 `0.41686 m`）；
>    - 上臂长 `0.350 m`（`link2 → link3`）、前臂长 `0.360 m`（`link4 → link5`）、腕到法兰 `0.10926 m`（`link7 → *_arm_end_effector_mount_link`）；
>    - 末端刚性变换链：`*_arm_end_effector_mount_link` → `*_gripper_flange_link` (`rpy=(+π/2,0,0)`) → `*_gripper_base_link` (`xyz=(0.0065,0,0)`) → `*_gripper_tcp_link` (`xyz=(0.13996,0,0), rpy=(-π/2,0,0)`)。两次 `±π/2` 绕 X 轴旋转精确抵消，因此 **`mount → tcp` 是纯平移刚体变换**：
>      $$T_{\text{mount} \to \text{tcp}} = \begin{bmatrix} I_3 & [0.14646,\; 0,\; 0]^T \\ \mathbf{0}^T & 1 \end{bmatrix}$$
> 3. **MJCF Site 说明**：原始 `galbot_one_golf_fixed_base.xml` 中没有 `<site>` 标签，末端帧是 `<body>` 节点 `left_gripper_tcp_link` 与 `right_gripper_tcp_link`。Phase 2 `galbot_g1_sim` 可直接通过 Mink `FrameTask(frame_name="{side}_gripper_tcp_link", frame_type="body")` 求解，或在封装场景 XML 中 `<include>` 原模型并挂接 `left_grasp_site` / `right_grasp_site`（不改动原资产文件）。

### 4.2 YAM ↔ G1 基坐标系、末端坐标系与夹爪精确映射

#### (1) 基坐标系对齐（World / Base Frame）

| 维度 | YAM (`yam_box_visual.xml`) | Galbot G1 (`base_link`) | 映射关系 |
|---|---|---|---|
| 坐标轴定义 | `+X` 前、`+Y` 左、`+Z` 上 | `+X` 前、`+Y` 左、`+Z` 上 | **旋转对齐为单位阵 $R_{\text{yam} \leftarrow \text{g1\_base}} = I_3$** |
| 桌面高度 | `z_table_yam = 0.780 m` | 实测物理/仿真桌面 `z_table_g1`（如 `0.68–0.78 m`） | 仅需常值平移偏移 $\Delta \mathbf{t} = [t_x,\; 0,\; t_z]^T$ |
| 双臂基座 | `(0.2525, ±0.31, 0.780)`（臂距 `0.62 m`） | 官方 `init_q` 下肩部约 `(0.014, ±0.208, 1.101)`（臂距 `0.417 m`） | $t_z = 0.780 - z_{\text{table,g1}}$；$t_x = x_{\text{center,yam}} - x_{\text{center,g1}}$（使 G1 操作中心对齐 YAM 桌面中心 `x ≈ 0.50 m`） |
| Home TCP 位置 | 左 `[0.4584, +0.3196, 1.1354]`<br/>右 `[0.4125, -0.3004, 1.1573]`（桌面上方 `~0.36 m`） | 经 IK 将 G1 初始双爪放于 `p_yam_home - Δt` 附近可达位姿（例如距桌面 `+0.25..+0.35 m`, `y ≈ ±0.25..0.30 m`） | $\mathbf{p}_{\text{yam}} = \mathbf{p}_{\text{g1\_tcp}} + \Delta \mathbf{t}$ |

> **设计依据**：Ora 的 20D `state` 编码的是绝对末端位置（带训练数据归一化统计 `norm_stats`），将 G1 桌面工作区通过 $\Delta \mathbf{t}$ 平移至 YAM 桌面工作区中心，可确保本体感知 `state` 落在模型训练分布内，同时动作块中的位置增量 $\Delta \mathbf{p}^{(k)}$ 为平移不变、1:1 等比例映射（单位均为米）。

#### (2) 末端坐标系对齐（EE Frame Transform，左右臂完全一致）

经 MuJoCo 实测几何核验：
- **YAM `left_grasp_site` / `right_grasp_site`**：
  - 夹爪前伸方向（Approach）：**`+Z`**；两指开合方向（右指 → 左指）：**`-X`**；腕部 D405 安装侧：**`-Y`**。
- **G1 `left_gripper_tcp_link` / `right_gripper_tcp_link`**：
  - 夹爪前伸方向（Approach）：**`+X`**；两指开合方向（右指 → 左指）：**`+Y`**；腕部 D405 安装侧：**`+Z`**。

由此唯一确定右手正交转换矩阵 $\mathbf{R}_{\text{g1\_tcp} \leftarrow \text{yam\_grasp}} \in SO(3)$（$\det = +1$，**左右臂相同**）：

$$\mathbf{R}_{\text{g1\_tcp} \leftarrow \text{yam\_grasp}} = \begin{bmatrix} 0 & 0 & 1 \\ -1 & 0 & 0 \\ 0 & -1 & 0 \end{bmatrix}, \qquad \mathbf{R}_{\text{yam\_grasp} \leftarrow \text{g1\_tcp}} = \mathbf{R}_{\text{g1\_tcp} \leftarrow \text{yam\_grasp}}^T = \begin{bmatrix} 0 & -1 & 0 \\ 0 & 0 & -1 \\ 1 & 0 & 0 \end{bmatrix}$$

**完整双向编码/解码流水线**：
1. **观测编码（G1 `base_link` → Ora 20D `state`）**：
   $$\mathbf{p}_{\text{yam}} = \mathbf{p}_{\text{g1\_tcp}} + \Delta \mathbf{t}, \qquad \mathbf{R}_{\text{yam}} = \mathbf{R}_{\text{g1\_tcp}} \cdot \mathbf{R}_{\text{g1\_tcp} \leftarrow \text{yam\_grasp}}, \qquad \mathbf{r}_{6\text{d}} = \text{rotmat\_to\_rot6d}(\mathbf{R}_{\text{yam}})$$
2. **动作解码（Ora 20D `actions[k]` + `anchor` → G1 `base_link` 下目标 TCP）**：
   $$\mathbf{p}_{\text{g1\_tcp,goal}}^{(k)} = (\mathbf{p}_{\text{yam,anchor}} + \Delta \mathbf{p}^{(k)}) - \Delta \mathbf{t} = \mathbf{p}_{\text{g1\_tcp,anchor}} + \Delta \mathbf{p}^{(k)}$$
   $$\mathbf{R}_{\text{g1\_tcp,goal}}^{(k)} = \left(\Delta \mathbf{R}^{(k)} \cdot \mathbf{R}_{\text{yam,anchor}}\right) \cdot \mathbf{R}_{\text{g1\_tcp} \leftarrow \text{yam\_grasp}}^T = \Delta \mathbf{R}^{(k)} \cdot \mathbf{R}_{\text{g1\_tcp,anchor}}$$
   其中 $\Delta \mathbf{R}^{(k)} = \text{rot6d\_to\_rotmat}(\Delta \mathbf{r}_{6\text{d}}^{(k)})$。可见因为世界系旋转为 $I_3$ 且姿态增量为左乘，旋转增量在两个坐标系中**完全保真且无须额外伴随变换**；但 `state` 编码中的绝对姿态必须经过 $\mathbf{R}_{\text{g1\_tcp} \leftarrow \text{yam\_grasp}}$ 对齐，否则模型读取的初始姿态先验将偏转 120°！
3. **Track 1 WBC 目标换算（TCP → `*_arm_end_effector_mount_link`）**：
   $$\mathbf{R}_{\text{mount,goal}}^{(k)} = \mathbf{R}_{\text{g1\_tcp,goal}}^{(k)}, \qquad \mathbf{p}_{\text{mount,goal}}^{(k)} = \mathbf{p}_{\text{g1\_tcp,goal}}^{(k)} - \mathbf{R}_{\text{g1\_tcp,goal}}^{(k)} \cdot \begin{bmatrix} 0.14646 \\ 0 \\ 0 \end{bmatrix}$$

#### (3) 夹爪宽度映射（G1 物理 `0..0.12 m` / 保守 `0.085 m`）

- **G1 物理行程 vs 工程上限**：`galbot_sdk` 文档（`__init__.pyi:3077`）标明 G1 夹爪开口宽度范围 `0.0 .. 0.12 m`；结合 YAM 线性夹爪有效开口（`2 × 0.0475 = 0.095 m`）与安全余量，本系统锁定保守上限 **`W_MAX = 0.085 m`**（`W_MIN = 0.0 m`）。
- **真机 SDK 映射（`width_m ↔ g_ora ∈ [0, 1]`，`0 = open, 1 = closed`）**：
  - 下发目标：`width_m = float(np.clip((1.0 - g_ora) * 0.085, 0.0, 0.085))`
  - 状态编码：`g_ora = float(np.clip(1.0 - gripper_state.width / 0.085, 0.0, 1.0))`（读取自 `GalbotRobot.get_gripper_state(G1JointGroup.left_gripper).width`）
- **MuJoCo 仿真映射（`*_gripper_joint ∈ [0.0, 1.703] rad`）**：
  - 经 MuJoCo 实测 `left_gripper_joint = 0.0 rad` 时两指原点距 `0.1373 m`（全开），`0.85 rad` 时为 `0.0867 m`，`1.703 rad` 时为 `0.0123 m`（指垫接触全闭）。
  - Phase 2 `galbot_g1_sim` 将 `g_ora ∈ [0, 1]` 映射为 `q_grip = 0.85 + g_ora * (1.703 - 0.85)`（对应开口 `0.085 m → 0.0 m`），读取状态时执行严格逆变换 `g_ora = clip((q_grip - 0.85) / (1.703 - 0.85), 0.0, 1.0)`，保证仿真视觉开口宽度与真机一致。

### 4.3 双轨控制技术规格（Track 1 WBC 末端流控 vs Track 2 本地 7-DoF IK + 关节流控）

下表所有 `galbot_sdk` 签名均直接核验自 HPU `/data/galbot/lib/galbot_sdk/g1/__init__.pyi`：

| 对比维度 | Track 1：WBC 末端任务空间实时流控 | Track 2：本地 7-DoF IK + 关节流控（**Phase 2/3 首通主路径**） |
|---|---|---|
| **核心控制 API（精确签名）** | `GalbotRobot.set_end_effector_command(poses: Sequence[Sequence[float]], end_effector_frames: Sequence[str], reference_frames: Sequence[str] = []) -> ControlStatus`（`__init__.pyi:3044-3063`）<br/>停止/保持：`clear_end_effector_command(hold: bool = False) -> ControlStatus`（`__init__.pyi:2248-2258`）<br/>状态读取：`get_wbc_end_effector_poses() -> dict[str, list[float]]`（返回 `lee_pose`, `ree_pose`, `head_pose`，`__init__.pyi:2765-2771`） | 单帧 30 Hz 流控：`GalbotRobot.set_joint_commands(joint_commands: Sequence[JointCommand], joint_groups: Sequence[str] = [], joint_names: Sequence[str] = [], time_from_start_s: float = 0.0) -> ControlStatus`（`__init__.pyi:3088-3110`）<br/>批量轨迹下发：`GalbotRobot.set_joint_commands_batch(trajectory: Trajectory) -> ControlStatus`（`__init__.pyi:3111-3131`）<br/>慢速归位：`set_joint_positions(joint_positions, joint_groups, joint_names=[], is_blocking=True, speed_rad_s=0.2, timeout_s=15.0)`（`__init__.pyi:3132-3154`） |
| **夹爪控制 API** | `set_gripper_command(end_effector: str, width_m: float, velocity_mps: float = 0.03, effort: float = 5, is_blocking: bool = True) -> ControlStatus`（流控时传 `is_blocking=False`, `velocity_mps=0.1`, `effort=10.0`，`__init__.pyi:3064-3087`） | 同左，或在 `set_joint_commands` 中包含 `G1JointGroup.left_gripper` / `right_gripper`（此时 `JointCommand.position = width_m`，且 `velocity`/`effort` 生效，`__init__.pyi:3100`） |
| **位姿/帧格式约束** | 每行 `[x, y, z, qx, qy, qz, qw]`（米 + **xyzw 四元数**，注意与 MuJoCo wxyz 相反）；HPU `galbot_g1-v2.2/wbc/g1.yaml` 配置的 `ee_frame` 为 `["left_arm_end_effector_mount_link", "right_arm_end_effector_mount_link"]`；`reference_frames=[]` 默认 `"world"`，须显式传 `["base_link", "base_link"]` 或核验 `world == base_link` | 在 Companion PC 运行 7-DoF Mink+DAQP（或阻尼最小二乘 DLS）IK，输出 `joint_groups=["left_arm", "right_arm"]` 共 14 个臂部目标角（rad）；注意普通关节仅 `JointCommand.position` 生效（`__init__.pyi:3098`） |
| **XCU 模式与控制器依赖** | 需从默认 `DATA_COLLECTION_MODE` 切换至 `WORKING_MODE`（启动 `service_motion_plan` 与 WBC 任务空间接口），并验证 `get_wbc_end_effector_poses()` 非空 | **零 XCU 模式改动**：直接兼容当前 `DATA_COLLECTION_MODE` 下的 `left_arm_pvt_ctrl_teleop` / `right_arm_pvt_ctrl_teleop` 与 `left_gripper_ctrl` / `right_gripper_ctrl` |
| **腿/头意外联动风险** | **中高（需实测确认）**：HPU `galbot_g1-v2.2/wbc/g1.yaml` 中 `task_1/task_2` 未配置 `masked_cols`（不同于 `longarm_wdls.yaml` 显式屏蔽 `[0..6]`），默认 WBC 为全身求解，可能引起腿部/躯干随动 | **零风险**：仅向 `joint_groups=["left_arm", "right_arm"]` 下发指令，从接口层物理隔离 `leg`、`head`、`chassis` |
| **与官方示例关系** | `example5_execute_vla.py:19-23` 明确推荐给 EE-pose 输出的 VLA 模型使用；WBC 内部运行于 `250 Hz` 并自带 `30 Hz` 低通滤波 | `example5_execute_vla.py:272-305`（`execute_action_chunk` 调用 `set_joint_commands`）演示了完整的 20–30 Hz VLA 动作块流控范式；`set_joint_commands_batch` 文档明确标注适用于 VLA 批量轨迹下发 |
| **工程采用策略** | 作为 **Phase 3 性能进阶轨（`--track track1`）**：在 `WORKING_MODE` 下验证不会误动腿/头后开启，用于对比跟踪精度与延迟 | 作为 **Phase 2 唯一仿真轨 + Phase 3 首通默认轨（`--track track2`）**：仿真与真机共享同一套本地 7-DoF IK、FOH 播放器与安全护栏 |

#### Track 2 本地 7-DoF IK 求解器规格（`g1_ora/kinematics/ik_7dof.py`）

- **依赖**：直接复用 Companion PC `.venv` 已安装的 `mujoco==4.2.0`、`mink==1.4.0`、`daqp==0.12.1`（CPU-only）。
- **单臂任务栈**（左右臂各维护独立 7-DoF 子链配置，锁定 `leg_joint1..5` 与 `head_joint1..2` 于当前/标定值）：
  1. **末端位姿任务**：`mink.FrameTask(frame_name=f"{side}_gripper_tcp_link", frame_type="body", position_cost=2.0, orientation_cost=1.0, lm_damping=1.0)`；
  2. **虚拟领导者连续性任务**：`mink.PostureTask(model, cost=continuity_cost)`，目标设为上一拍 leader 解 $q_{\text{seed}}$，默认 `continuity_cost = 0.2 / (30.0 * control_dt)`（对齐 `yam_box`），消除 5 步块内与跨块分支跳变；
  3. **7-DoF 零空间构型正则**：弱 `mink.PostureTask(model, cost=0.02)`，目标锚定舒适肘部下垂参考角 `q_ref`（参考 HPU `g1.yaml` / `longarm_wdls.yaml`），抑制 1 维冗余自由度的肘部缓慢漂移；
  4. **硬关节限位**：`mink.ConfigurationLimit(model)`，并收紧肘部奇异边界（`left_arm_joint4 <= -0.25 rad`，`right_arm_joint4 >= +0.25 rad`）；
  5. **迭代与回退**：每行最多 `max_evaluations = 24` 次 QP 精化（实测双臂 5 行约 `3–8 ms`，远低于 `33.3 ms` 步长）；若单臂不可达，返回满足所有关节限位与护栏的最优有限解并上报 `ik_error_m` 诊断指标。
- **FOH 轨迹播放与下发**：
  - 对 5 行 IK 关节结（`knots: (5, 16)`）实施与 `yamctl.LinearChunkPlayback` 等价的一阶保持（FOH）线性插值，受 `speed ∈ [0.25, 1.0]` 控制步长 `dt_eff = (1/30) / speed`；
  - 默认以 `30 Hz` 流式调用 HPU Bridge 转发 `set_joint_commands(..., joint_groups=["left_arm", "right_arm"])` + 非阻塞 `set_gripper_command`（亦可通过 `--batch` 切换 `set_joint_commands_batch(Trajectory)` 下发整块 5 点轨迹，由底层 PVT 控制器插补）。
  - **控制器切换警示**（`__init__.pyi:3328-3333`）：若任何调试步骤切入了高优先级 `*_pvt_bypass_ctrl`，回退 PVT 时不可直接调 `switch_controller()`，必须严格按 `stop_controller(group) → release_controller(group) → acquire_controller(pvt_ctrl) → start_controller(group)` 顺序执行。

---

## 5. Phase 2 → Phase 3 三阶段渐进式安全护栏与上线验收标准

为确保零撞桌、零自碰撞、零误动底盘/腿部，真机上线强制通过以下三个顺序门控阶段，**上一阶段未全部勾选通过严禁进入下一阶段**：

### 阶段 1（Phase 2）：纯 MuJoCo 闭环仿真验证（`galbot_g1_sim`）

- **目标**：在无真机风险环境下跑通 `Google Colab (Ora 9B + Voice :8779) ↔ Companion PC Playground UI (:8770) ↔ galbot_g1_sim (:8790)` 全链路。
- **构建内容**：基于 `/home/galbot/galbot_ws/src/galbot_one_golf_description/mjcf/galbot_one_golf_fixed_base.xml` 叠加虚拟桌面（高度与真机操作台对齐）和 3 路渲染相机（头顶 `960×540` 匹配 `f=649.46 px` + 左右腕 `640×360` 挂接于 `*_wrist_camera_link`），锁定 `leg`/`head`。
- **退出门槛**：
  1. 20D `state` 编码 ↔ `actions` 锚定解码单元测试误差 `< 1e-5`（含左右臂旋转矩阵、世界系左乘增量与夹爪 `[0,1]` 往返）；
  2. 本地 7-DoF IK 在 100 组随机可达桌面位姿下收敛率 `100%`、单块 5 行耗时 `< 15 ms`、无关节限位越界；
  3. 通过浏览器语音/文本输入指令（如 `"pick up the red block"`），确认 Ora 正常推理、输出文本/语音并驱动仿真 G1 双臂平滑完成桌面抓取动作，Pause / Home / Reset / 断连恢复全部正常。

### 阶段 2（Phase 3a）：真机只读镜像检查（`galbot_g1 --readonly`）

- **目标**：连接真实 G1 HPU，**HPU Bridge 启动只读硬开关（物理跳过所有 `set_*` 写指令）**，验证感知、外参、方向与通信。
- **强制核验清单**：
  1. **后台资源清理**：确认已停用或无冲突于 HPU 现有 `/home/galbot/galbot-camera-shots/robot_server.py --port 8092`，HPU Bridge 持久流 `get_rgb_data(..., once=False)` 三路稳定 `≥ 28 FPS`，CPU/内存余量充足。
  2. **三路视觉人工签核**：在 Playground UI 查看 `base_0_rgb`（`960×540` 去畸变+虚拟俯仰）与 `left_wrist_0_rgb` / `right_wrist_0_rgb`（`640×360`），确认：**色彩正确（无 BGR/RGB 反转）**、**头部无黑边且工作桌面居中**、**双腕指尖朝向与左右方向正确（无 180° 倒置）**。
  3. **FK 与实体尺度核对**：读取当前真机关节角并计算 `left_gripper_tcp_link` / `right_gripper_tcp_link` 的 `base_link` 坐标，用卷尺核对夹爪中心离地高度及桌面高度 $z_{\text{table,g1}}$，实测偏差 `< 15 mm`；确认 Playground 3D 视图与真机姿态实时一致。
  4. **开环动作方向干检**：向 Colab 发送简单测试指令（如 `"raise your left hand slightly"` / `"open and close the right gripper"`），在只读模式下记录 Ora 返回的 20D `actions`、变换后的 G1 TCP 目标位移 $\Delta \mathbf{p}$ 与 7-DoF IK 求解关节增量 $\Delta \mathbf{q}$，人工确认方向与符号 100% 正确（绝无左右反转或上下反向）。
  5. **网络与时延测量**：通过 `scripts/test_remote_ora.py` 实测 Colab Policy 与 Voice 的 `RTT p50/p90`，据此确定阶段 3 的初始 `speed`（`0.25`）。

### 阶段 3（Phase 3b）：真机五重硬护栏 + `0.25×` 空中干跑 → 桌面渐进联调

所有护栏在 **Companion PC `galbot_g1` Adapter 与 HPU Bridge 两侧双重执行**（任一侧拦截即拒发并锁存故障）：

| 护栏编号 | 护栏名称 | 精确参数与判定公式 | 触发动作 |
|---|---|---|---|
| **G1** | **桌面 Z 地板硬限位 (Z-Floor)** | `z_tcp >= z_table_g1 + z_margin`（初期干跑 `z_margin = +0.050 m`；首次桌面接触测试 `+0.025 m`；实操抓取确认标定后最低 `+0.005 m`） | 截断/拒发目标，记录 `z_floor_clamp` 告警 |
| **G2** | **躯干禁入包络 & 工作空间围栏 (Torso BBox)** | 禁入躯干/头部盒：`x_tcp < 0.25 m` 且 `|y_tcp| < 0.24 m`；允许工作区：`x_tcp ∈ [0.22, 0.78] m`, `|y_tcp| <= 0.58 m`, `z_tcp ∈ [z_floor, 1.30] m`；双臂间距 `||p_L - p_R|| >= 0.08 m` | 拒绝越界目标并触发安全 Hold |
| **G3** | **单步位移/关节增量钳位 (Step Clamp)** | 笛卡尔单步钳位：`||Δp_step|| <= 0.015 m`、`Δθ_step <= 5.0°`；关节单步钳位：`|Δq_i| <= 0.05 rad`；软件关节限速初期 `0.30 rad/s`（稳态放宽不超过 `0.80 rad/s`，远低于 URDF `1.5 rad/s`）；夹爪强制 `width_m ∈ [0.0, 0.085] m`、`effort <= 10.0 N·m` | 超限截断并告警；单步超标 `> 3×` 直接锁存故障 |
| **G4** | **`0.25×` 空中干跑与渐进提速** | 桌面清空物体，操作员全程手持物理急停按钮（E-Stop）：① `set_joint_positions(..., speed_rad_s=0.12)` 慢速移至 Home；② 锁定 UI `speed = 0.25` 执行空中无物体指令干跑（每步 `133 ms`）；③ 验证跟随平滑后依次升至 `0.50 → 0.75`；仅当远程 RTT 允许时评估 `1.0` | 随时可通过 UI **Pause**、浏览器断连或物理 **E-Stop** 立即中止 |
| **G5** | **实时看门狗与故障锁存 (Watchdog & Fault Latch)** | 对齐 `Ora/docs/real-alignment.md`：相机帧龄 `> 250 ms`（首帧 `1 s`）；关节反馈过期 `> 100 ms` 或含 NaN/Inf；PC↔HPU 心跳中断 `> 150 ms`；实测关节超速 `> 3.0 rad/s` 持续 `20 ms`；跟随误差 `|q_cmd - q_meas| > 0.35 rad` 持续 `50 ms` | **立即锁存故障并原地 Hold**（Track 2 停止下发新轨迹并锁定当前 `q_meas`；Track 1 调用 `clear_end_effector_command(hold=True)`）；同时清零所有待执行队列，必须待故障消失且人工点击 UI **Resume** 后方可继续 |

---

## 6. Phase 2 / Phase 3 实施清单与接口检查表

- **Phase 2（离线 MuJoCo 仿真，零硬件依赖）**：
  1. 实现 `g1_ora/kinematics/frame_align.py`（YAM ↔ G1 基座平移 + 固定旋转 $R_{\text{g1\_tcp} \leftarrow \text{yam\_grasp}}$ + 夹爪 `[0,1] ↔ [0,0.085 m] / [0.85,1.703 rad]`）；
  2. 实现 `g1_ora/kinematics/ik_7dof.py`（7-DoF Mink+DAQP + 零空间肘部正则 + FOH 插值）与 `g1_ora/safety/guardrails.py`；
  3. 实现 `g1_ora/adapters/galbot_g1_sim.py` 与 `scripts/run_g1_station.py`，接入 `Ora/ora/playground/station_server.py:StationServer`；
  4. 连接 Google Colab Policy Server + Voice Worker + Companion PC Playground UI，跑通端到端语音/文本闭环抓取。
- **Phase 3（真机部署与双轨验证）**：
  1. 实现 `g1_ora/vision/camera_align.py`（`HEAD_LEFT_CAMERA` 单次查表鱼眼去畸变+虚拟俯仰、`D405` 旋转核验）；
  2. 在 HPU（Python 3.8）部署 `g1_ora/hpu_bridge/bridge_server.py`（`--readonly` 与 `--enable-control` 双模式，`once=False` 三路 30 FPS JPEG + 状态采集 + 服务端硬护栏）；
  3. 完成阶段 2 只读镜像核验（视觉方向、FK 尺度、开环动作符号）；
  4. 启用 Track 2（默认）进行 `0.25×` 空中干跑 → 桌面单物体抓取 → 多步长上下文交互；
  5. 可选进阶：按官方流程切换 XCU 至 `WORKING_MODE` 实测 Track 1（`set_end_effector_command`），对比 Track 1 与 Track 2 的末端跟踪精度与平滑度。
