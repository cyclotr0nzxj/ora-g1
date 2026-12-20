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
| [`docs/`](docs/) | 部署架构、硬件摸底、性能实验和零样本抓取复盘 |
| [`recordings/`](recordings/) | 已采集的 MCAP 记录、腕部 RGB-D 样本和预览图 |
| [`tests/`](tests/) | 单元、Mock Bridge、仿真及 WebSocket 集成测试 |
| [`Ora/`](https://github.com/amazon-far/Ora/tree/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da) | 上游 Ora，Git 子模块固定在 `a5a61e6` |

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

## 实验与测试

离线分析已有录制，无需连接机器人或模型服务。

```bash
.venv/bin/python scripts/analyze_mcap.py recordings/*5d0c.mcap

MUJOCO_GL=egl PYTHONPATH=.:Ora .venv/bin/python -m pytest -q tests
```

当前版本在配套电脑上运行上述测试的结果为 **146 项全部通过**（0 失败、0 跳过）。配置和姿态测试以真机工位的 JSON 标定参数为预期值，并验证姿态目标符合关节限位及只读模式零写入。

已完成仿真、真机只读接入及桌面抓放实验。抓取精度、Track 1/Track 2 对照和实机安全链仍在持续验证，现有记录包含失败和人工介入的案例。

## 文档索引

| 文档 | 主题 |
| --- | --- |
| [Phase 0](docs/phase0_audit.md) | G1 硬件、SDK、视觉与部署环境 |
| [Phase 1](docs/phase1_architecture.md) | 三端架构、StationAdapter 协议与坐标映射 |
| [Phase 4](docs/phase4_speed_wbc_long_tasks.md) | 时延、WBC 对照与长程任务计划 |
| [Colab 部署指南](colab/README.md) | 远程推理、语音、隧道与连通性测试 |
| [Zero-shot 5d0c](docs/zero_shot_5d0c/README.md) | 真实抓取记录、执行故障、IK 偏差和离线复算 |

## 上游与依赖

- [amazon-far/Ora](https://github.com/amazon-far/Ora) 提供 VLA 模型、推理服务及 Playground。其代码和许可证保留在固定版本的子模块中。
- Galbot G1 SDK、机器人描述文件和网格资产需从对应供应商或合法来源单独获取。模型权重按上游 Ora 的说明下载。
