# ALOHA 三相机双臂快递条码分拣（WALL-OSS-0.5）项目完整存档与交接手册

- **归档日期**：`2026-12-23`
- **任务定义**：双臂 ALOHA（`aloha_wx250s` 主臂 + `aloha_vx300s` 从臂）+ 三路 RealSense D405 RGB 相机（`camera_high` + `camera_wrist_left` + `camera_wrist_right`，`640×480 @ 30Hz`），识别起始白盒上的快递条码朝向：若条码朝上直接右臂抓取，若条码朝下则双臂空中协同翻面，高空悬停亮码约 `1 s`，最后放入右侧目标框（支持目标框内留有旧快递件的泛化场景）。
- **默认指令（Prompt）**：
  `"inspect the parcel, flip it if the barcode is facing down, hold it up briefly, and place it into the target zone"`

---

## 一、 三端存档总览（双机互备 + 本地代码/报告归档）

### 1. ALOHA 工控机（`jodell@192.168.1.68`，容器：`aloha_env_stable`）
| 路径 | 大小 / 条数 | 内容说明 |
| :--- | :--- | :--- |
| `/home/jodell/aloha_data/parcel_barcode_threecam_v2/` | `2.0 GB` / `84 条` | **v2 正式 SFT 原始示教数据集**（30Hz HDF5，按 4 类连续编号：`0-26` 空框正面、`27-48` 空框反面、`49-67` 有件反面、`68-83` 有件正面） |
| `/home/jodell/aloha_data/parcel_rollouts_v2/12_12363/` | `2.2 GB` / `40 条` | **真机 4×10 闭环盲测完整轨迹库**（20Hz JPEG-HDF5 + `rollout_summary.csv`，含成功/失败阶段标签与模型预测块记录） |
| `/home/jodell/aloha_data/parcel_dagger_v2/12_12363/` | `583 MB` / `10 条` | **第一档 HG-DAgger / Flow-DPO 在线人工接管纠偏轨迹**（`Cat3_有件反面` 满 `10/10` 条，含精确接管帧 `policy/intervention` 与被拒模型轨迹 `policy/takeover_rejected_abs32`） |
| `/home/jodell/aloha_data/parcel_barcode_threecam_v1/` | `4.5 GB` / `77 条` | v1 第一版示教数据集（历史存档） |
| `/home/jodell/aloha_data/parcel_sorting/` | `6.7 MB` | 部署、采集、Bringup 与休眠脚本全集（含 `deploy_parcel_walloss05.py`、`run_deploy_parcel.sh`、`sleep_parcel_arms.sh`、`record_parcel_threecam_v2.sh`） |

### 2. H100 训练与推理服务器（`jodell@192.168.1.48 -p 10022`）
| 路径 | 大小 | 内容说明 |
| :--- | :--- | :--- |
| `/home/jodell/wallx-parcel-sorting/models/wall-oss-0.5/` | 基座模型 | 自变量开源 `WALL-OSS-0.5` 基座权重（4.17B：Qwen2.5-VL + MoT Flow Action Expert） |
| `/home/jodell/wallx-parcel-sorting/checkpoints/aloha_parcel_walloss05_v2/` | `26 GB`（3 个精选 ckpt） | **v2 分层学习率微调保留的 Top-3 权重**（`11_11412`、`12_12363`、`14_14264` + 全 15 轮评测表 `all_15_epochs_grasp_mae.json`；**全局最优部署权重为 `12_12363`**） |
| `/home/jodell/wallx-parcel-sorting/data/aloha_parcel_lerobot_v3_v2/` | `398 MB` | 经尾帧静止裁切 + 30Hz→20Hz 重采样后的 84 条 LeRobot v3 训练数据集 |
| `/home/jodell/wallx-parcel-sorting/data/aloha_parcel_v2_norm_stats.json` | `3.5 KB` | 84 条 v2 数据重算的 14 维状态/相对动作归一化统计量 |
| `/home/jodell/wallx-parcel-sorting/raw_hdf5/` | `~4.8 GB` | **ALOHA 原始数据异机完整备份**（包含 `parcel_barcode_threecam_v2`、`parcel_rollouts_v2/12_12363`、`parcel_dagger_v2/12_12363`） |
| `/home/jodell/wallx-parcel-sorting/aloha_client_backup_20261223/` | `6.7 MB` | ALOHA `/home/jodell/aloha_data/parcel_sorting/` 客户端脚本异机完整镜像 |
| `/home/jodell/wallx-parcel-sorting/wallx_custom_20261223.patch` | `26 KB` | 对官方 `wall-x` 仓库的所有定制改动补丁（分层验证集划分、3组差异化学习率、Fast-OT/VJP 异步 RTC 采样器、Serving 接口） |

### 3. 本地工作区归档（`E:\antigravity\jodell_parcel_handoff\`）
- `v2_training_prep/`：
  - `deploy_parcel_walloss05.py`（支持同步分块、`--rtc` 异步流式引导、`--save-rollout` 4×10 盲测录制、`--dagger` 脚踏空格零跳变在线接管）
  - `run_deploy_parcel.sh`（自动清理 FastDDS 僵尸锁、自动打通 H100 SSH 隧道、自动识别在线 ckpt）
  - `run_aloha_serve.sh`（H100 WebSocket 推理服务守护启动与热切换脚本）
  - `aloha_hdf5_to_lerobot_v3.py`（尾帧静止裁切 + 30Hz→20Hz 转换脚本）
  - `aloha_parcel_walloss05_v2.yml`（v2 分层学习率训练配置）
  - `eval_v2_grasp_mae.py` & `all_15_epochs_grasp_mae.json`（15 个 Epoch 按 4 类抓取点右臂 MAE 完整评测结果）
- `archive_20261223/`：
  - `sft_4x10_rollout_summary.csv`（40 组真机盲测逐条明细）
  - `dagger_cat3_10ep_summary.csv`（10 组 Cat3 在线人工纠偏逐条明细）
  - `aloha_scripts/`（`sleep_parcel_arms.sh`、`start_bringup_parcel_threecam.sh`、`record_parcel_threecam_v2.sh`、`record_episodes_parcel_rgb.py`）
  - `h100_patches/`（`wallx_custom_20261223.patch`、`rtc_sampler.py`、`wallx_git_status_20261223.txt`）
  - `reports/`（`walloss05_v2_loss_curve.html` 交互式 Loss & 4类抓取 MAE 曲线、`_diag_40_f1_strip.jpg`、`_cam_extrinsic_overlay_check.jpg`、`train_v2_20261221.log`）

---

## 二、 核心训练配置与真机评测基线（存档备查）

### 1. v2 SFT 训练关键超参（`aloha_parcel_walloss05_v2.yml`）
- **分层验证集切分**：按 4 类各留 2 条共 8 条验证集 `[13, 26, 37, 48, 58, 67, 75, 83]`，76 条训练集（裁切后有效起始帧 `15,219` 帧 @ 20Hz，`1 epoch = 951 steps`，共 `15 epochs = 14,265 steps`）。
- **三组差异化学习率（`lr_groups`）**：
  - `vision`（视觉编码器）：`3e-6`
  - `vlm`（多模态主干）：`1e-5`
  - `action_expert`（动作流专家）：`3.5e-5`
- **关键 Checkpoint 指标对比**：
  - `2_2853`（Epoch 3，`val_loss` 最低 `0.01453`）：验证集 4 类抓取点平均右臂 MAE = `6.45°`（欠拟合）
  - **`12_12363`（Epoch 13，真机部署选用最优权重）**：验证集 4 类抓取点平均右臂 MAE = **`4.55°`**（`C1: 4.23°, C2: 5.02°, C3: 5.24°, C4: 3.71°`）

### 2. 真机 4×10（40 次）纯 SFT 闭环盲测结果（权重 `12_12363`）
| 类别 | 任务场景 | 成功率 | 成功/失败明细 |
| :--- | :--- | :--- | :--- |
| `Cat1_空框正面` | 目标框空 + 条码朝上 | **60.0%** (`6/10`) | `6 s`, `4 f1` |
| `Cat2_空框反面` | 目标框空 + 条码朝下需翻面 | **10.0%** (`1/10`) | `1 s`, `7 f1`, `2 f2` |
| `Cat3_有件反面` | 目标框有旧件 + 条码朝下需翻面 | **0.0%** (`0/10`) | `10 f1` |
| `Cat4_有件正面` | 目标框有旧件 + 条码朝上 | **30.0%** (`3/10`) | `3 s`, `5 f1`, `1 f2`, `1 f3` |
| **总计** | **4 类共 40 组闭环测试** | **25.0%** (`10/40`) | **30 次失败中 26 次（86.7%）集中于 `f1` 首抓偏高 3~5 cm** |

### 3. 已完成的工程改进与半程 DAgger 资产
1. **三阶段近距定焦与闭环伺服优化**：将近距定焦触发门限收紧至真实快递上方（`R_waist >= 0.22, R_sh >= -0.34`，锁步缩短至 `14` 步），并完成了目标框放件回位即时停机逻辑。
2. **脚踏空格零跳变 HG-DAgger / Flow-DPO 在线接管系统**：实现了双主臂 `wx250s` 限位镜像跟随 + 锚定相对增量零跳变接管（`0.000 rad` 切换跳变）+ 智能夹爪防空夹/防掉件离合器 + 脚踏防连发消抖。
3. **已采集落盘 `Cat3_有件反面` 10/10 条高质量在线纠偏数据**（`dagger_0000` ~ `dagger_0009`），可直接与 40 条盲测数据组合用于后续 HG-DAgger / Flow-DPO 或离线价值函数训练。

---

## 三、 后续随时重启复现指南（3 条命令）

如果未来任何时候需要重新演示或继续推进本课题：

1. **H100 启动推理服务（后台守护模式）**：
   ```bash
   bash /home/jodell/wallx-parcel-sorting/scripts/run_aloha_serve.sh --daemon 12_12363
   ```
2. **ALOHA 终端 1 启动三相机 + 四臂底层驱动**：
   ```bash
   bash /home/jodell/aloha_data/parcel_sorting/start_bringup_parcel_threecam.sh
   ```
3. **ALOHA 终端 2 启动异步 RTC 自主部署（或加 `--dagger` 在线接管）**：
   ```bash
   # 纯自主异步 RTC 演示：
   bash /home/jodell/aloha_data/parcel_sorting/run_deploy_parcel.sh --rtc

   # 脚踏空格在线接管采集：
   bash /home/jodell/aloha_data/parcel_sorting/run_deploy_parcel.sh --dagger
   ```
4. **收工机械臂安全休眠**：
   ```bash
   bash /home/jodell/aloha_data/parcel_sorting/sleep_parcel_arms.sh
   ```
