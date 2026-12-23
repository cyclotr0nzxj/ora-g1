---
description: Galbot G1 真机统一关节空间复位规则与服务启停规范
---

# Galbot G1 真机操作规则

## 统一复位流程（`g1_pose_helper.py`）

凡用户要求对 Galbot G1 真机进行**复位、归位、或躯干/头部/手臂/手肘回正**时，统一采用 HPU 端 `scripts/g1_pose_helper.py` 的关节空间复位流程。

> **不要**单独依赖 Track 1 UI 的笛卡尔 **Home** 按钮来复位：它只拉回末端位姿，既无法解开 7-DoF 肘部在冗余零空间内的翻转，也无法复位漂移的腿/躯干（`leg_joint1–5`）和头部（`head_joint1–2`）关节。

### 1. 强制前置安全检查
在停止服务和执行任何关节运动前，先通过 `HpuBridgeClient('tcp://192.168.1.88:8780')` 读取当前 `leg_q`、`head_q`、`left_arm`、`right_arm`，使用 `G1ArmIK7DoF` + `mujoco.mj_collision` 沿当前关节到 `home_profiles.raised` 的线性插值路径（至少 41 个采样点）核验：
- 零自碰撞（`contact.dist < -0.002` 的接触数为 `0`）
- 末端和肘部离桌高度安全（`min_tcp_z`、`min_elbow_z` 高于桌面）
- 双臂间距安全（`min_iad` 留足余量）

若检出碰撞风险或异常状态，必须**立即中止并向用户汇报**，不得强制执行 `--execute`。

### 2. 标准执行步骤

#### (1) 停止占用 SDK 的服务（按顺序，勿在同条命令内 `pkill -f` 误杀自身）
- 停止本地 `scripts/run_g1_station.py` 与 `Ora/ora/playground/server.py`（用 `[s]cripts/...`、`[O]ra/...` 或明确 PID）。
- 停止 HPU 上的 `g1_ora.hpu_bridge.bridge_server`（确保 `GalbotRobot()` 独占 SDK）。

#### (2) 在 HPU 按需分阶段缓慢复位
在 `hpu` 的 `~/ora_g1_bridge` 目录执行（带上 `LD_LIBRARY_PATH=/data/galbot/lib:${LD_LIBRARY_PATH:-} PYTHONPATH=~/ora_g1_bridge:/data/galbot/lib:${PYTHONPATH:-}`）：
- 若 `max(|leg_q - leg_profiles.raised|) > 0.02 rad`：
  ```bash
  python3 -u scripts/g1_pose_helper.py --config ~/ora_g1_bridge/g1_ora/config/g1_station.json --stage leg-raised --max-speed 0.08 --execute
  ```
- 若 `max(|head_q - head_q_cfg|) > 0.02 rad`：
  ```bash
  python3 -u scripts/g1_pose_helper.py --config ~/ora_g1_bridge/g1_ora/config/g1_station.json --stage head-down --max-speed 0.08 --execute
  ```
- 双臂与手肘复位（统一执行，速度严禁超过 `0.15 rad/s`）：
  ```bash
  python3 -u scripts/g1_pose_helper.py --config ~/ora_g1_bridge/g1_ora/config/g1_station.json --stage arms-home --arm both --max-speed 0.12 --execute
  ```

每一步均须确认返回退出码 `0` 且 `sdk_status: "SUCCESS"`。

#### (3) 恢复三端服务（每条本地服务必须独立后台启动）
1. 在 `hpu` 启动 `g1_ora.hpu_bridge.bridge_server`（沿用当前实验参数，如 `--enable-control --track track1 --z-margin 0.035`），通过 `HpuBridgeClient` 校验 `get_info`（`wbc_ready=True`、`faults={}`）以及双臂镜像对称、腿/头零漂移。
2. 本地以**独立命令**（禁止链在 `&&` 后）启动站端并等待 `STATION_READY`：
   ```bash
   nohup setsid /home/galbot/文档/ora-g1/.venv/bin/python -u scripts/run_g1_station.py \
     <沿用当前实验参数> \
     </dev/null >/tmp/ora_station_8790.log 2>&1 &
   disown
   ```
3. 本地以**独立命令**启动 UI（沿用当前有效的 `--model` 地址）：
   ```bash
   nohup setsid /home/galbot/文档/ora-g1/.venv/bin/python -u Ora/ora/playground/server.py \
     --host 127.0.0.1 --port 8770 \
     --model <当前有效模型URL> \
     --station ws://127.0.0.1:8790 \
     --task tabletop_pick_place \
     </dev/null >/tmp/ora_playground_8770.log 2>&1 &
   disown
   ```

#### (4) 独立命令验证存活
在**单独一条**命令中用以下检查确认服务未随 shell 退出而回收：
- `ps -eo pid,ppid,args | grep -E 'scripts/run_g1_station\.py|Ora/ora/playground/server\.py' | grep -v grep`
- `ss -tlnp | grep -E ':(8770|8790)\b'`（两个端口均须处于 `LISTEN`）
- `curl -fsS http://127.0.0.1:8770/api/health`（须返回 `"ready": true`）
