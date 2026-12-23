# Track 1 · T1 立式纸盒抓放基线实验总结（S1–S9）

本目录归档 Galbot G1 在 **Track 1（WBC 末端位姿控制）** 冻结配置下的第一阶段立式纸盒抓放真机复盘报告与离线诊断数据。本阶段已收尾，暂停提速与参数调优，待厂商确认近限位保持语义后另开对照实验。

## 实验条件

| 项目 | 设置 |
| --- | --- |
| 模型推理 | Colab `NVIDIA L4`（FP8，Ora 9B，`ctx=16384`，Cloudflare HTTP2 隧道） |
| 控制模式 | Track 1（SDK WBC，`cmd_ee_wbc`，`left/right_arm_end_effector_mount_link`） |
| 执行速度 | `0.10×`（站端 `--max-speed-scale 0.15`） |
| 桌面与护栏 | `z_table_g1=0.7500 m`，`z_table_sdk_m=0.7156 m`，`--z-margin 0.035`（`z_floor=0.7506 m`），`--guardrail-mode dry_run` |
| 相机配置 | `yam_box`（头部 `960×540`，双腕 `640×360`） |
| 任务物体 | 蓝绿色立式纸盒 → 金色盘子（共 9 次现场记录，8 份 MCAP，S2 缺录包） |

## 总体结果（S1–S9）

| 指标 | 结果 | 口径说明 |
| --- | --- | --- |
| **首次抓起** | **44.4% (4/9)** | 首次闭爪即抓起（S3、S4、S5、S6） |
| **最终稳定留盘** | **33.3% (3/9)** | 松爪撤手后盒子稳定留在盘内（S3、S4、S5；S6 现场记成功，复核为倒在盘沿） |
| **全程自主稳定留盘** | **11.1% (1/9)** | 全程无人工恢复/追加提示词（仅 S5） |

| 轮次 | MCAP | 首次抓起 | 稳定留盘 | 自主留盘 | 现场与录包复核 |
| --- | --- | :---: | :---: | :---: | --- |
| S1 | [track1t1s1.mcap](../../recordings/track1t1s1.mcap) | 否 | 否 | 否 | 左手未夹住，盒倒后触发 `left:finger_clearance` |
| S2 | 缺失 | 否 | 否 | 否 | 现场报告达到下限，缺录包 |
| S3 | [track1t1s3.mcap](../../recordings/track1t1s3.mcap) | 是 | 是 | 否 | 右臂第 5 关节超速暂停（近第 2 关节上限），人工继续后完成 |
| S4 | [track1t1s4.mcap](../../recordings/track1t1s4.mcap) | 是 | 是 | 否 | 持物往复横移，追加提示词后完成 |
| S5 | [track1t1s5.mcap](../../recordings/track1t1s5.mcap) | 是 | 是 | 是 | 全程无故障、无追加指令，盒子直立留盘（可作基线参照） |
| S6 | [track1t1s6.mcap](../../recordings/track1t1s6.mcap) | 是 | 否 | 否 | 现场记成功，松爪撤手后横跨盘沿 |
| S7 | [track1t1s7.mcap](../../recordings/track1t1s7.mcap) | 否 | 否 | 否 | 抓空，右臂多次报 `feedback_stalled`（第 2 关节近上限） |
| S8 | [track1t1s8.mcap](../../recordings/track1t1s8.mcap) | 否 | 否 | 否 | 碰倒后触发 `right:z_floor_violation` |
| S9 | [track1t1s9.mcap](../../recordings/track1t1s9.mcap) | 否 | 否 | 否 | 碰倒触发 `right:finger_clearance`，后续保持阶段出现持续关节振荡 |

> 说明：同组内存在起始姿态、摆位与纸盒状态差异（如 S1 头部俯仰与左臂第 3 关节偏离默认、S9 纸盒顶面有折痕），不可用本组 9 次样本归因单一变量。

## S9 右臂持续关节振荡诊断摘要

对 `track1t1s9.mcap` 最后一个动作块结束（`67.33 s`）至 `Home` 事件（`83.72 s`）之间的 `67.5–83.0 s` 进行离线复核（详见 [track1t1s9_wbc_diagnosis.html](track1t1s9_wbc_diagnosis.html) 与原始 465 行数据 [track1t1s9_wbc_67_5-83s.csv](track1t1s9_wbc_67_5-83s.csv)）：

- 465 次 `cmd_ee_wbc` 回包全部返回 `SUCCESS`，世界系下的双臂末端安装座目标位置与四元数逐项不变。
- 右臂第 2 关节持续顶在本地模型上限 `92.135°` 以内约 `0.007°` 范围内，第 3、5 关节峰峰值分别达 **`18.14°`** 和 **`17.45°`**。
- 对比极值时刻（`82.18 s` 与 `82.98 s`），安装座位置仅差 **`0.25 mm`**、姿态差 `0.061°`，但肘参考点（`right_arm_link4`）摆动约 **`57 mm`**。
- 本地 6×7 雅可比零空间投影平方和占比约 **`99.8%`**，表明近限位条件下冗余姿态在零空间内持续往复调整（无 XCU 内部求解器日志，尚不能断言厂商求解器内部机制）。

## 收尾结论与后续计划

1. **暂停 Track 1 提速**：保留现有护栏与关节空间复位流程（已内建至 `move_home` / `_home_track1()`，并修复腕部 `link5/link7` CAD 凸包误判）。
2. **厂商确认**：核实 `clear_end_effector_command(hold=True)` 在当前 SDK 版本下保持的是实际关节姿态、当前末端位姿还是原目标，以及近限位跟踪不收敛时的推荐停止方式。
3. **下一组受控实验**：待振荡问题查清验证后单独开组，建议选用约 `50 mm` 哑光硬质泡棉方块，固定起始摆位和盘子位置，保留每轮完整 MCAP。

## 报告与数据索引

- [track1t1_s1-s9_review.html](track1t1_s1-s9_review.html) — S1–S9 九次真机复盘总览（交互式 HTML，含关键帧）
- [track1t1_review.html](track1t1_review.html) — S1–S5 第一组原始复盘报告（交互式 HTML）
- [track1t1s9_wbc_diagnosis.html](track1t1s9_wbc_diagnosis.html) — S9 右臂近限位关节振荡专项离线复核
- [track1t1s9_wbc_67_5-83s.csv](track1t1s9_wbc_67_5-83s.csv) — S9 保持阶段 465 条目标与反馈原始数据（m / rad / xyzw）
