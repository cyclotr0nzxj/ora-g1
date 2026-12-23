# Ora-G1 | Galbot G1 × Ora

**面向 Galbot G1 双臂机器人的 Ora 视觉-语言-动作（VLA）模型适配与实验平台。**

An experimental integration of Amazon's [Ora](https://github.com/amazon-far/Ora) with the Galbot G1 humanoid robot, covering simulation, real-robot station adapters, remote policy inference and offline evaluation.

本项目将 Ora Playground、G1 运动学与视觉处理和远程 GPU 推理连接起来，支持三路相机观测、5 步动作块执行、桌面抓放任务以及 MCAP 录制复盘。

## 系统架构

```mermaid
flowchart LR
    G1[Galbot G1<br/>双臂、夹爪、三路相机] <-->|Galbot SDK| HPU[HPU Bridge<br/>TCP / MsgPack · 8780]
    HPU <-->|机器人内网| ST[Companion PC<br/>G1 Station · 8790<br/>视觉对齐、IK、护栏]
    SIM[MuJoCo 仿真] <--> ST
    ST <-->|WebSocket / MsgPack| UI[Ora Playground<br/>Web UI · 8770]
    UI <-->|WSS| GPU[远程 GPU / Colab<br/>Ora 9B Policy · 18371<br/>可选 Voice · 8779]
```

- **仿真与真机**：`galbot_g1_sim` 和 `galbot_g1` 共用 Ora Station Server 接口。
- **双轨控制**：Track 1 通过 SDK WBC 发送末端位姿，Track 2 在配套电脑端求解 7-DoF IK 并流式下发关节目标。
- **视觉对齐**：头部鱼眼去畸变、腕部相机对齐与 RGB-D 重投影实验。
- **部署与诊断**：Colab GPU 启动工具、HPU Bridge、TM01 遥操作、MCAP 延迟和轨迹分析。

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| [`g1_ora/`](g1_ora/) | 真机及仿真适配器、HPU 协议、运动学、视觉、安全护栏、配置和遥操作 |
| [`scripts/`](scripts/) | 站点启动、配套电脑 UI、HPU 部署、标定和诊断脚本 |
| [`colab/`](colab/) | Ora GPU 推理 Notebook 和 Shell 启动器 |
| [`docs/`](docs/) | 部署架构、硬件摸底、性能实验、5d0c 验证与 Track 1 S1–S9 复盘 |
| [`recordings/`](recordings/) | 正式 MCAP 录制（含 S1–S9）、腕部 RGB-D 样本和预览图 |
| [`tests/`](tests/) | 单元、Mock Bridge、仿真及 WebSocket 集成测试 |
| [`Ora/`](https://github.com/cyclotr0nzxj/Ora/tree/6d8c1b2832b9bbefb9c34f1779581e81b4c8dcf0) | 基于上游 `amazon-far/Ora@a5a61e6` 的 Fork（分支 `ora-g1-track1`，固定在 `6d8c1b2`） |

## 快速开始

### 1. 获取源码并准备配套电脑环境

使用以下命令克隆仓库并安装配套电脑依赖。

```bash
git clone --recurse-submodules https://github.com/cyclotr0nzxj/ora-g1.git
cd ora-g1

git submodule update --init --recursive

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-companion.txt
```

配套电脑使用 Python 3.12，支持 CPU 运行站端及 UI。仿真、IK 和部分测试需要合法取得的 Galbot G1 MJCF 及其网格文件（当前代码使用 `/home/galbot/galbot_ws/src/galbot_one_golf_description/mjcf/galbot_one_golf_fixed_base.xml`）。如果模型放在其他位置，请根据本机路径调整 `g1_ora/sim/scene.py` 和 `g1_ora/kinematics/ik_7dof.py` 中的模型路径。

### 2. 本地仿真与 UI

在第一个终端启动 G1 仿真站端。

```bash
.venv/bin/python scripts/run_g1_station.py \
  --station-adapter galbot_g1_sim \
  --task tabletop_pick_place \
  --view-port 8791
```

在另一个终端启动 Playground。

```bash
./scripts/run_companion_playground.sh \
  --station ws://127.0.0.1:8790 \
  --view-port 8791
```

浏览器打开 [http://127.0.0.1:8770](http://127.0.0.1:8770)，可查看站点和相机预览。接入已启动的模型服务后即可运行策略。

### 3. 接入远程 Ora 模型

按照 [Colab 部署指南](colab/README.md) 运行 [Notebook](colab/ora_g1_colab_server.ipynb)，或在 GPU 节点执行 `colab/start_ora_colab.sh --low-latency`。部署脚本支持 A100 BF16 和 L4 FP8。将以下示例中的模型 URL 替换为服务返回的 WSS 地址。

```bash
.venv/bin/python scripts/test_remote_ora.py --model wss://YOUR_POLICY_URL

./scripts/run_companion_playground.sh \
  --model wss://YOUR_POLICY_URL \
  --station ws://127.0.0.1:8790 \
  --view-port 8791
```

### 4. G1 真机只读接入

在具备 `galbot_sdk` 1.10.0 的 HPU 上，根据 [部署脚本](scripts/deploy_hpu_bridge.sh) 配置并启动 Bridge。配套电脑可先执行部署预检。

```bash
./scripts/deploy_hpu_bridge.sh --dry-run
```

Bridge 启动后，将以下地址替换为本机 HPU 的地址。

```bash
.venv/bin/python scripts/run_g1_station.py \
  --station-adapter galbot_g1 \
  --hpu-url tcp://192.168.1.88:8780 \
  --readonly --track track2
```

真机控制仍处于实验验证阶段。站端与 Bridge 均默认只读。启用动作前应完成实机标定、故障处理和轨迹安全验证，并遵循设备厂商的操作规范。当前发现的故障传播和 IK 约束问题见 [5d0c 实验复盘](docs/zero_shot_5d0c/README.md)。

### 5. Track 1 与 Track 2 统一归位（Home）

Track 1 现已将**关节空间分阶段复位**直接内建到 HPU Bridge（`move_home`）与站端（`GalbotG1RealStation._home_track1()`）中，在 Playground UI 点击 **Home**（或故障弹窗里的 **Home**）即可完成完整复位，避免单纯笛卡尔 WBC Home 无法解开 7-DoF 肘部零空间翻转或恢复 `wbc_torso_head_drift` 的问题：

- **前置安全检查**：PC 端按 `leg` → `head` → `left_arm/right_arm` 路径采样运行 `G1ArmIK7DoF` + `MeshClearance` + `mujoco.mj_collision`（`dist < -0.002`）预检，核验零碰撞、网格/TCP/肘部离桌净距 ≥ 10 mm 及双臂间距余量；仅对同臂跨 `link6` 腕关节的 `link5`/`link7` CAD 凸包重叠假阳性放行。任一项不通过则在发送任何写指令前中止。
- **分阶段慢速执行**：HPU Bridge 依次执行 `clear_end_effector_command(hold=True)` → 打开夹爪 → `leg`（偏差 > `0.02 rad` 时，≤ `0.08 rad/s`）→ `head`（偏差 > `0.02 rad` 时，≤ `0.08 rad/s`）→ 双臂（`0.12 rad/s`，硬上限 ≤ `0.15 rad/s`）。复位期间暂停心跳超时与漂移误锁，结束后等待新鲜反馈并自动重锁 `_leg_q_ref` / `_head_q_ref`。
- **故障恢复边界**：`allow_recovery=True` 仅允许从 `wbc_torso_head_drift`、`heartbeat_timeout`、`cartesian_guard`、`joint_guard` 等可恢复故障直接复位；`sdk_*`、`hold_error`、`feedback` 等致命故障仍会被拦截。
- **跳过条件**：`if_away=True` 仅在腿、头、双臂、夹爪**全部**关节处于 Home 容差内且无故障时跳过。
- **手工应急复位**：若需离线绕过站端单独复位或排查服务，遵循 [AGENTS.md](AGENTS.md) 中的 `scripts/g1_pose_helper.py` 标准流程。

Track 2 的 Home 使用当前腿部姿态对应的 `home_profiles` 关节目标，在发送前采样检查关节路径、工作空间和模型碰撞距离，并保留至少 10 mm 的模型离桌间隙。归位速度受站点速度上限约束。轨迹结束后需要新的反馈，双臂每个关节误差不超过 1°，夹爪开度误差在容差内才算完成。

### 6. Track 1 桌面实验（T1 已收尾）

本工位实体桌面高 **75 cm**，要求指尖最低点离桌面至少 **1 cm**。配置文件 `g1_station.json` 中的 `z_table_g1=0.7500` 对应实体桌高，`track1_wbc.z_table_sdk_m=0.7156` 是同一桌面在 SDK 坐标系中的标定高度。不要把两个数互换。

- `guardrails.track1_finger_clearance_m=0.010` 是 PC 的 Track 1 净距。双臂各按 101 个夹爪开度的碰撞网格估算指尖最低点，额外留 0.5 mm 采样余量。估算不包含标定误差、形变或实机跟踪误差。
- 本阶段冻结基线参数为 `--track track1 --enable-control --guardrail-mode dry_run --z-margin 0.035 --max-speed-scale 0.15 --camera-profile yam_box`（对应 `z_floor=0.7506 m`，Colab L4 + `0.10×` 回放速度）。非严格模式下，活动臂的指令在安装座、抓垫和指尖各自的下限上预留 1 mm 跟踪余量；严格模式下禁止修正。起点、实测反馈、静止臂和 Home 均不修正。
- 录制时，`/policy/action` 保留原始动作和 `diagnostics`，限幅量见 `diagnostics.z_corrections`，被拒绝动作带 `rejected` 和 `reason`。按请求 `id` 匹配 `/execution`，只给已规划动作写入 `/action`。漂移跳过时，查看 `metrics.anchor_diagnostics` 的拍摄来源、锚点年龄、相对锚点位移和相对保持目标误差。
- **阶段收尾结论**：第一阶段 S1–S9 基线实验（首次抓起 `44.4%`、稳定留盘 `33.3%`、自主稳定留盘 `11.1%`）与 S9 右臂近限位零空间振荡离线诊断已归档至 [Track 1 T1 实验复盘](docs/track1_t1/README.md)。当前已暂停 Track 1 提速，待厂商确认 `clear_end_effector_command(hold=True)` 在近限位时的保持语义后再另开下一组对照实验。

## 实验与测试

离线分析已有录制，无需连接机器人或模型服务。

```bash
.venv/bin/python scripts/analyze_mcap.py recordings/*5d0c.mcap

MUJOCO_GL=egl PYTHONPATH=.:Ora .venv/bin/python -m pytest -q tests
```

当前版本在配套电脑上运行上述测试的结果为 **185 项全部通过**（0 失败、0 跳过）。配置和姿态测试以真机工位的 JSON 标定参数为预期值，并验证姿态目标符合关节限位及只读模式零写入。

已完成仿真、真机只读接入及桌面抓放实验。抓取精度、Track 1/Track 2 对照和实机安全链仍在持续验证，现有记录包含失败和人工介入的案例。

## 文档索引

| 文档 | 主题 |
| --- | --- |
| [Track 1 T1 复盘](docs/track1_t1/README.md) | S1–S9 纸盒抓放基线成绩、HTML 交互复盘与 S9 关节振荡诊断 |
| [AGENTS.md](AGENTS.md) | G1 真机手工关节空间复位规则与服务启停规范 |
| [Phase 0](docs/phase0_audit.md) | G1 硬件、SDK、视觉与部署环境 |
| [Phase 1](docs/phase1_architecture.md) | 三端架构、StationAdapter 协议与坐标映射 |
| [Phase 4](docs/phase4_speed_wbc_long_tasks.md) | 时延、WBC 对照与长程任务计划 |
| [Colab 部署指南](colab/README.md) | 远程推理、语音、隧道与连通性测试 |
| [Zero-shot 5d0c](docs/zero_shot_5d0c/README.md) | 真实抓取记录、执行故障、IK 偏差和离线复算 |
| [5d0c 修复验证](docs/zero_shot_5d0c/FIX_VALIDATION.md) | SDK 故障锁存与控制修复离线验证 |
| [离线验收记录](docs/zero_shot_5d0c/CANDIDATE_VALIDATION.md) | P0/P1 离线验收与真机交接 |

## 上游与依赖

- [amazon-far/Ora](https://github.com/amazon-far/Ora) 提供 VLA 模型、推理服务及 Playground。本仓库子模块指向 Fork [cyclotr0nzxj/Ora](https://github.com/cyclotr0nzxj/Ora) 的 `ora-g1-track1` 分支（基于上游 `a5a61e6`，补充 Track 1 `0.10×` 速度、reasoning 后刷新观测、跳帧防死锁与 MCAP 诊断记录）。
- Galbot G1 SDK、机器人描述文件和网格资产需从对应供应商或合法来源单独获取。模型权重按上游 Ora 的说明下载。
