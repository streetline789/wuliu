# wuliu — 快递异形件双臂自动识别、翻面亮码与目标框分拣（ALOHA + WALL-OSS-0.5）

面向交叉带分拣机供件工位，解决**异形、软袋/纸盒快递小件**的双臂自动识别条码朝向、**反面双臂空中协同翻面**、**高空悬停亮码（~1 s）**以及**放入目标框（含框内已有旧快递件泛化）**的端到端视觉-语言-动作（VLA）控制与在线人工接管后训练采集管线。

- **技术路线**：自变量开源 VLA **`X-Square-Robot/wall-x` + `wall-oss-0.5` (`4.17B` Qwen2.5-VL + MoT Flow Action Expert)** + 异步实时分块引导（**`Fast-OT / PiGDM RTC`**）+ 在线脚踏零跳变人机共驾采集（**`HG-DAgger / Flow-DPO --dagger`**）
- **硬件平台**：双臂 ALOHA（`aloha_wx250s` 主臂 + `aloha_vx300s` 从臂，3 路 RealSense D405 RGB：`camera_high` + `camera_wrist_left` + `camera_wrist_right`）+ 单卡 H100（80 GB，端口 `32195` WebSocket 远程推理）
- **完整归档与交接手册**：[docs/PROJECT_ARCHIVE_20261223.md](docs/PROJECT_ARCHIVE_20261223.md)

---

## 一、仓库目录结构

```text
wuliu/
├── README.md                                        # 项目总览、v2 训练/评测结果与全套操作速查
├── docs/
│   ├── PROJECT_ARCHIVE_20261223.md                  # 三端完整数据存档清单、实验指标与交接文档
│   ├── NEXT_STEPS.md                                # 阶段演进路线图
│   └── eval_v2/                                     # v2 15轮抓取MAE曲线、4×10真机盲测与DAgger统计表
│       ├── walloss05_v2_loss_curve.html             # 交互式 Train/Val Loss + 3组LR + 4类抓取MAE(°) 曲线
│       ├── all_15_epochs_grasp_mae.json             # 15 个 Epoch 按 4 类分层验证集抓取点右臂 MAE 全表
│       ├── sft_4x10_rollout_summary.csv             # 12_12363 真机 4×10 (40组) 闭环盲测逐条记录
│       ├── dagger_cat3_10ep_summary.csv             # Cat3_有件反面 10 组在线人工接管纠偏记录
│       ├── _cam_extrinsic_overlay_check.jpg         # 训练首帧 vs 部署实时三相机 50/50 外参零漂移核验图
│       └── _diag_40_f1_strip.jpg                    # 40 组盲测首抓接触帧视觉诊断拼图
├── aloha_collection/                                # ALOHA 端：三相机驱动、v2 采数、异步 RTC 部署与在线接管
│   ├── scripts/
│   │   ├── start_bringup_parcel_threecam.sh         # 启动 3 相机 + 4 臂 ROS2 Bringup（关闭腰部相机）
│   │   ├── record_parcel_threecam_v2.sh             # v2 11秒 (330步@30Hz) 三相机批量采数入口
│   │   ├── record_parcel_threecam_30s.sh            # v1 30秒三相机采数入口
│   │   ├── record_episodes_parcel_rgb.py            # 纯 RGB 采集核心（帧率审计、RGB->BGR 修正）
│   │   ├── deploy_parcel_walloss05.py               # 真机部署客户端（支持同步 / --rtc / --save-rollout / --dagger）
│   │   ├── run_deploy_parcel.sh                     # 自动清理 FastDDS 锁、打通 H100 隧道、自动识别在线 ckpt
│   │   ├── sleep_parcel_arms.sh                     # UDPv4 防卡死机械臂一键安全归位休眠脚本
│   │   ├── sleep_single_gel.sh / .py                # 关节限位预检与休眠辅助脚本
│   │   ├── capture_4cams_preview.sh                 # 多路相机离线抓拍预览
│   │   └── lib/                                     # 启动姿态预检 (1.25 rad) 与夹爪限速保护库
│   └── configs/
│       ├── aloha_stationary_threecam.yaml           # 三相机硬件配置（camera_high + 左右腕 D405）
│       ├── tasks_config_parcel.yaml                 # parcel_barcode_threecam_v1 / v2 任务参数
│       └── capture_session_threecam.json            # 相机序列号与会话元信息
└── h100_wallx/                                      # H100 端：LeRobot v3 转换、分层 LR 训练、RTC 推理服务
    ├── configs/
    │   ├── aloha_parcel_walloss05_v2.yml            # v2 正式配置（4类分层验证 + 3组差异化 LR + 15 Epochs）
    │   ├── aloha_parcel_v2_norm_stats.json          # v2 84 条轨迹 14 维状态/相对动作归一化统计量
    │   ├── aloha_parcel_walloss05.yml               # v1 基础训练配置
    │   └── aloha_parcel_walloss05_cont_ep12.yml     # v1 续训参考配置
    ├── patches/
    │   └── wallx_aloha_fsdp_and_serving.patch       # 对 X-Square-Robot/wall-x 的完整定制补丁
    └── scripts/
        ├── aloha_hdf5_to_lerobot_v3.py              # ALOHA HDF5 (30Hz) -> LeRobot v3 (20Hz, 智能裁尾) 转换器
        ├── eval_v2_grasp_mae.py                     # 4 类分层验证集抓取点右臂 MAE 确定性 Flow 评测脚本
        ├── rtc_sampler.py                           # H100 训练无关 RTC 软掩码流匹配前缀引导采样器 (Fast-OT / VJP)
        ├── run_aloha_train_v2.sh                    # v2 单卡 H100 FSDP2 全参数分层 LR 微调启动脚本
        ├── run_aloha_train.sh                       # v1 微调启动脚本
        ├── run_aloha_serve.sh                       # H100 WebSocket 推理守护服务（支持 --daemon <ckpt> 热切换）
        └── smoke_test_walloss05.py                  # H100 显存与延迟基准冒烟脚本
```

---

## 二、v2 数据集、分层学习率微调与真机 4×10 评测基线

### 1. v2 四类别示教数据与分层训练（`aloha_parcel_walloss05_v2.yml`）
- **数据规模**：共 **84 条** 11s 内完成的高速三相机示教轨迹（`0-26` 空框正面、`27-48` 空框反面、`49-67` 有件反面、`68-83` 有件正面）。
- **按类别分层切分**：每类留 2 条共 **8 条分层验证集** `[13, 26, 37, 48, 58, 67, 75, 83]`，**76 条训练集**（尾帧静止裁切 + 30Hz→20Hz 重采样后共 `15,219` 有效起始帧，`1 epoch = 951 steps`，训练 `15 epochs = 14,265 steps`）。
- **三组差异化学习率（`lr_groups`）**：`vision: 3e-6`、`vlm: 1e-5`、`action_expert: 3.5e-5`（从 `wall-oss-0.5` 基座起训）。
- **Checkpoint 选型（拒绝仅看 `val_loss`）**：
  - `2_2853`（Epoch 3，`val_loss` 最低 `0.01453`）：4 类抓取点右臂平均 MAE 为 `6.45°`（动作尚未收敛）；
  - **`12_12363`（Epoch 13，全局最优抓取精度）**：4 类抓取点右臂平均 MAE 降至 **`4.55°`**（基座为 `15.58°`；各子类：`Cat1 4.23° / Cat2 5.02° / Cat3 5.24° / Cat4 3.71°`）。

### 2. 真机 4×10 闭环盲测结果（权重 `12_12363`）
| 类别 | 场景定义 | 闭环成功率 | 结果拆分（`s`=成功, `f1`=首抓, `f2`=翻面, `f3`=放件） |
| :--- | :--- | :--- | :--- |
| `Cat1_空框正面` | 目标框空 + 条码朝上 | **60.0%** (`6/10`) | `6 s`, `4 f1` |
| `Cat2_空框反面` | 目标框空 + 条码朝下需翻面 | **10.0%** (`1/10`) | `1 s`, `7 f1`, `2 f2` |
| `Cat3_有件反面` | 目标框有旧件 + 条码朝下需翻面 | **0.0%** (`0/10`) | `10 f1` |
| `Cat4_有件正面` | 目标框有旧件 + 条码朝上 | **30.0%** (`3/10`) | `3 s`, `5 f1`, `1 f2`, `1 f3` |
| **合计** | **40 组全闭环盲测** | **25.0%** (`10/40`) | **86.7% 失败（`26/30`）集中于 `f1` 首抓合爪偏高 3~5 cm** |

![40组盲测首抓诊断拼图](docs/eval_v2/_diag_40_f1_strip.jpg)

---

## 三、H100 + ALOHA 真机部署与在线接管速查命令

### 1. H100 启动推理守护服务（端口 `32195`）
```bash
# 后台守护模式加载最优权重 12_12363（支持随时无缝热切换其它 ckpt）
bash /home/jodell/wallx-parcel-sorting/scripts/run_aloha_serve.sh --daemon 12_12363
```

### 2. ALOHA 终端 1：启动三相机 + 四臂底层驱动
```bash
bash /home/jodell/aloha_data/parcel_sorting/start_bringup_parcel_threecam.sh
```

### 3. ALOHA 终端 2：预检 / 异步 RTC 自主部署 / 4×10 盲测录制 / 脚踏在线接管
```bash
# 1) 零电机指令闭环预检（核验三路相机 + H100 隧道 + 异步 RTC 前缀钉死误差）
bash /home/jodell/aloha_data/parcel_sorting/run_deploy_parcel.sh --dry-run --rtc

# 2) 纯自主异步双线程 RTC 流畅分拣（默认 Fast-OT ~240ms + 5cm 近距定焦 + 放件回位即停）
bash /home/jodell/aloha_data/parcel_sorting/run_deploy_parcel.sh --rtc

# 3) 4×10 分类计分板 + 零阻塞闭环 HDF5 轨迹录制
bash /home/jodell/aloha_data/parcel_sorting/run_deploy_parcel.sh --rtc --save-rollout

# 4) 第一档 HG-DAgger + Flow-DPO 脚踏空格零跳变在线人工接管采集
#    （主臂实时限位镜像跟随；脚踩空格=0跳变卸力接管，再踩空格=无缝交还模型继续闭环）
bash /home/jodell/aloha_data/parcel_sorting/run_deploy_parcel.sh --dagger
```

### 4. ALOHA 收工安全休眠
```bash
# 在部署终端按 q 退出后，运行 UDPv4 安全休眠脚本让从臂平滑归位
bash /home/jodell/aloha_data/parcel_sorting/sleep_parcel_arms.sh
```
