# Galbot G1 Phase 0 硬件与 SDK 摸底报告

## 1. 网络拓扑

| 节点 | 主机名 | 有线网口 / IP | 链路状态 | 说明 |
|---|---|---|---|---|
| **配套电脑 (Companion PC)** | 配套电脑 | `enp2s0`: `192.168.1.99/24` | 1000 Mbps 直连 G1 | 另有 `wlp4s0`: `192.168.1.123/24`（默认网关 `192.168.1.1` 访问外网） |
| **XCU（运动控制域）** | `galbot-xcu` (`ssh xcu`) | `eth0`: `192.168.1.66/24`<br>`eth1`: `192.168.100.66/24` | 连通配套电脑与 HPU | 内部路由指向 `192.168.100.88` |
| **HPU（高层计算域）** | `galbot-echo` (`ssh hpu`) | `eth1`: `192.168.1.88/24` (1000 Mbps)<br>`eth0`: `192.168.100.88/24` (1000 Mbps) | 连通配套电脑与 XCU | 无默认外网网关（离线内网节点） |

> SSH 免密别名已在 `~/.ssh/config` 配好：`ssh xcu`（`root@192.168.1.66`）与 `ssh hpu`（`galbot@192.168.1.88`），复用本地 `ssh-agent` 加密密钥 `~/.ssh/id_ed25519`。

---

## 2. 硬件与系统规格

### XCU (`galbot-xcu`)
- **板卡与 CPU**：Semidrive Kunlun D9 (`d9_d9350_ap1_ref`)，4 核 ARM Cortex-A55
- **内存与存储**：6.3 GB RAM（无 Swap），根分区 3.9 GB（剩余 2.0 GB）
- **系统与环境**：Ubuntu 18.04.5 LTS，无 GPU，Python 3.6.9
- **运行服务与启动模式**：`galbot_remote_ctl`、`galbot_chassis_service`、`singorix_wbcs_main /userdata/user_config/data_collection`；XCU 配置文件 `/userdata/user_config/mode_service_config_default.toml` 默认开机进入 `DATA_COLLECTION_MODE`（不启动 `service_motion_plan`/MPS），切换至 `WORKING_MODE` 后会启动 MPS（`GalbotMotion`）与对应任务空间服务。
- **策略**：**保持只读，不修改 XCU**（仅在启用 Track 1 时按官方流程切换模式）。

### HPU (`galbot-echo`)
- **型号**：**NVIDIA Jetson AGX Orin 64GB** (`Jetson AGX Orin Developer Kit`)
- **CPU / 内存 / 存储**：12 核 ARMv8，61 GiB 统一内存（约 44 GiB 可用），1.8 TB NVMe（1.7 TB 可用）
- **系统与 CUDA**：Ubuntu 20.04.6 LTS（L4T R35.6.0 / JetPack 5.1.x），CUDA 11.4，Python 3.8.10
- **深度学习栈**：PyTorch `2.1.0a0+41361538.nv23.06`（`torch.cuda.is_available() == True`，设备 `Orin`）

### 机器人本体信息（实测 `get_device_information` / `get_bms_information`）
- **型号**：Galbot G1（设备序列号已隐去）
- **版本**：`hardware_version=2.2`，`firmware_version=GBS_1.18.2.0.rc68`，`bodyType=A`，`leftArmType=A22`，`rightArmType=A22`
- **电源状态**：电量 `50.4%`，电压 `48.69 V`，温度 `20.6 °C`

---

## 3. `galbot_sdk` 1.10.0 与控制器摸底（HPU 实测）

- **安装位置与依赖**：
  - Python 包：`/data/galbot/lib/galbot_sdk`（内置 Python 3.8–3.14 aarch64 `.so` 绑定）
  - 原生动态库：`/data/galbot/lib/libgalbot_sdk.so.1.10.0`
  - 启动环境变量：`LD_LIBRARY_PATH=/data/galbot/lib:$LD_LIBRARY_PATH` 与 `PYTHONPATH=/data/galbot/lib:$PYTHONPATH`
- **已验证只读 API（`GalbotRobot`）**：
  - `init(sensors)`、`get_device_information()`、`get_bms_information()`
  - `get_joint_positions(groups)`、`get_joint_states(...)`、`get_gripper_state(ee)`
  - `get_rgb_data(camera_id, RgbOutputFormat.JPEG, once=False)`、`get_camera_intrinsic(camera_id)`、`get_sensor_extrinsic(camera_id, "base_link")`、`get_synced_observation(...)`
- **可用控制 API（`GalbotRobot`）**：
  - 实时关节流控：`set_joint_commands(...)`、`set_joint_commands_batch(trajectory)`（文档明确标注适用于 VLA 推理批量轨迹点下发）
  - 点位阻塞控制：`set_joint_positions(...)`
  - 夹爪控制：`set_gripper_command(end_effector, width_m, velocity_mps=0.03, effort=5, is_blocking=True)`（G1 物理行程 `0–0.12 m`，工程保守上限 `0.085 m`）
  - 末端 WBC 实时流控（Track 1）：`set_end_effector_command(...)`（WBC 任务空间 30 Hz 流式控制；HPU 官方示例 `/data/galbot/bin/galbot_sdk_examples/python/example5_execute_vla.py` 明确推荐面向 EE-pose 输出的 VLA 模型使用该接口）
- **当前活跃控制器**：
  - `left_arm_pvt_ctrl_teleop`、`right_arm_pvt_ctrl_teleop`
  - `head_pvt_ctrl_teleop`、`leg_pvt_ctrl_teleop`
  - `left_gripper_ctrl`、`right_gripper_ctrl`、`chassis_twist_ctrl`

### 实测注意事项与避坑
1. **`DATA_COLLECTION_MODE` 下的 `GalbotMotion().init()` 超时与双轨控制策略**：当前 XCU 的 `/userdata/user_config/mode_service_config_default.toml` 默认开机进入 `DATA_COLLECTION_MODE`，该模式**省略了 `service_motion_plan`（MPS）**，因此 `GalbotMotion().init()` 会等待 `waiting for mps init...` 约 30s 后返回 `False`，且 `get_wbc_end_effector_poses()` 返回空列表（`{'head_pose': [], 'ree_pose': [], 'lee_pose': []}`）。切换至 `WORKING_MODE` 可启动 MPS；同时，面向 30 Hz 实时 VLA 末端笛卡尔控制，保持**双轨控制策略**完整并行：
   - **Track 1（WBC 末端任务空间实时流控）**：在 `WORKING_MODE` 下使用 `GalbotRobot.set_end_effector_command` 进行 WBC 任务空间 30 Hz 流式控制（`/data/galbot/bin/galbot_sdk_examples/python/example5_execute_vla.py` 明确推荐给 EE-pose 输出的 VLA 模型）。
   - **Track 2（本地 7-DoF IK + 关节流控）**：在站端基于 `galbot_one_golf_fixed_base.urdf` 做本地 7-DoF IK 求解，再通过 `GalbotRobot.set_joint_commands` / `set_joint_commands_batch` 下发双臂关节流控轨迹（不依赖 MPS，可在当前默认模式下直接闭环）。
2. **后台相机进程占用**：当前 HPU 上已有 `/home/galbot/galbot-camera-shots/robot_server.py --port 8092` 在后台运行（约占 119% CPU、2.3 GB 内存）。Phase 3 启动我们自己的 HPU Bridge 前需注意资源竞争。
3. **相机采图模式**：`get_rgb_data(..., once=True)` 每帧都会重新创建 NvMMLite 解码块且有效帧率极低；切换为持久流模式 `once=False` 后三路均稳定跑满 `30.0 FPS`。

---

## 4. 三路视觉实测规格

| 逻辑视角 | G1 SensorType | 原生分辨率 & 实测帧率 | 相机模型 / 畸变 | 单帧 JPEG 大小 | Ora 目标尺寸 & 预处理 |
|---|---|---|---|---|---|
| **top** | `HEAD_LEFT_CAMERA` | `1280×992 @ 30.0 FPS` | `s56-fisheye` (`kannala_brandt`)<br>`K=[486.25, 0, 652.13; 0, 486.26, 480.43; 0, 0, 1]`<br>`D=[0.2353, -0.0098, -0.1236, 0.0452]` | ~112 KB | **需鱼眼去畸变 + 裁剪缩放至 `960×540`** |
| **left_wrist** | `LEFT_ARM_CAMERA` | `640×360 @ 30.0 FPS` | Intel RealSense `D405` (`Inverse Brown Conrady`) | ~58 KB | 原生匹配 `640×360` |
| **right_wrist** | `RIGHT_ARM_CAMERA` | `640×360 @ 30.0 FPS` | Intel RealSense `D405` (`Inverse Brown Conrady`) | ~43 KB | 原生匹配 `640×360` |

- `HEAD_LEFT_CAMERA` 在 `base_link` 下外参：`[0.1794, 0.0276, 1.0658, 0.5126, -0.5124, 0.488, -0.4864]`
- **传输带宽估算**：三路 JPEG @ 30 FPS 合计约 `51 Mbps`，仅占 `1000 Mbps` 有线网口带宽的约 `5%`。

---

## 5. 最终锁定的三端协同部署架构

由于 HPU 为 **Jetson AGX Orin 64GB**（Ubuntu 20.04 / CUDA 11.4 / Python 3.8），无法满足 Ora 9B + `envs/voice` 对 CUDA 12.x、现代 PyTorch/vLLM 环境以及实时闭环推理吞吐的要求，确定采用以下三端分离架构：

1. **HPU 端（`hpu` / `192.168.1.88`）**：轻量 `galbot_sdk 1.10.0` Bridge（Python 3.8），负责三路 30 FPS JPEG 推流、关节/夹爪状态读取、安全限幅以及双轨控制下发（Track 1：`WORKING_MODE` 下 `set_end_effector_command` WBC 末端流控；Track 2：`set_joint_commands` / `set_joint_commands_batch` 关节流控 + 夹爪指令）。
2. **配套电脑端（`192.168.1.99`）**：运行 Ora Playground Web UI（端口 `8770`）、`galbot_g1_sim`（MuJoCo）与 `galbot_g1`（真机）Station Adapter、本地 7-DoF IK（Track 2）、头部鱼眼去畸变及浏览器语音收音/播音。
3. **外部 GPU 推理端（已锁定为 Google Colab：首选 A100 BF16，次选 L4 FP8，避免 T4）**：运行 **Ora 9B Policy Server**（`--preset real`，SGLang 后端：A100 优先 BF16，L4 回退 FP8 并配合 `--drafter none` 等显存安全配置；T4 16 GB 显存不足且架构不满足要求，明确规避）与 **`envs/voice`（端口 `8779`，`faster-whisper` + `Kokoro-82M`）**，通过 HTTPS/WSS 隧道接入配套电脑。
