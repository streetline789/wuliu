# wuliu — 快递异形件双臂自动抓取与找条形码面（ALOHA + WALL-OSS-0.5）

面向中国邮政交叉带分拣机人工供件工位，解决散乱**异形、挤压快递小件**（褶皱软塑袋、压扁纸盒、不规则件）的双臂自动抓取与**翻转寻找条形码面**问题。

- **当前选定技术路线**：自变量开源 VLA **`X-Square-Robot/wall-x` + `wall-oss-0.5` (`4.17B`)** + 外环条码解码硬闭环
- **第一阶段（当前）**：在实验室 **ALOHA 双臂平台**（纯 3 相机：`camera_high` 顶视 + 左右腕 D405，**关闭腰部相机与 GelSight**）采集 30s 示教数据，在 **H100** 上微调并跑通真机 Demo
- **第二阶段（后续）**：更换**高速工业双臂 + 吸夹一体末端**，直接复用本仓库的 `wall-x` 训练、WebSocket 推理与扫码闭环管线

> 详细执行路线与操作细节请见：[docs/NEXT_STEPS.md](docs/NEXT_STEPS.md)

---

## 一、仓库目录结构

```text
wuliu/
├── README.md                                        # 项目总览与全套操作命令速查
├── docs/
│   └── NEXT_STEPS.md                                # 接下来要做的 6 步完整工程路线图
├── aloha_collection/                                # ALOHA 端：三相机 Bringup、30s 采数与双臂安全复位
│   ├── scripts/
│   │   ├── start_bringup_parcel_threecam.sh         # 启动 3 相机 Bringup（顶视 + 双腕，关闭腰部相机）
│   │   ├── record_parcel_threecam_30s.sh            # 30 秒 (900步@30Hz) 三相机纯 RGB 批量采数脚本
│   │   ├── record_episodes_parcel_rgb.py            # 纯 RGB 采集核心（跳过 10s 等待、帧率审计、RGB->BGR 修正）
│   │   ├── sleep_single_gel.sh                      # 主臂 + 从臂安全休眠复位入口（all / followers）
│   │   ├── sleep_single_gel.py                      # 关节限位预检与安全回休眠位核心
│   │   ├── capture_4cams_preview.sh                 # 离线抓拍多路相机视角预览脚本
│   │   ├── deploy_parcel_walloss05.py               # 双从臂自主分拣 WebSocket 部署客户端（支持 --dry-run / --speed-scale）
│   │   ├── run_deploy_parcel.sh                     # 自动建立 H100 免密 SSH 隧道并启动真机部署
│   │   └── lib/
│   │       ├── leader_start_sanity.py               # 启动前四臂姿态偏差预检门限（1.25 rad）
│   │       ├── leader_exit_torque.py                # 采集结束主臂力矩释放辅助
│   │       └── single_gel_gripper_safety.py         # 右夹爪下限保护与限速模块
│   └── configs/
│       ├── aloha_stationary_threecam.yaml           # 三相机硬件配置（camera_high + 左右腕 D405）
│       ├── tasks_config_parcel.yaml                 # parcel_barcode_threecam_v1 任务定义（900步 @ 30Hz）
│       └── capture_session_threecam.json            # 数据集会话元信息
└── h100_wallx/                                      # H100 端：LeRobot v3 转换、WALL-OSS-0.5 微调与推理服务
    ├── configs/
    │   └── aloha_parcel_walloss05.yml               # ALOHA 14-DoF 全量微调 (4.17B) 配置（每 1000 步保存 BF16 检查点）
    ├── patches/
    │   └── wallx_aloha_fsdp_and_serving.patch       # FSDP2 低内存 BF16 保存 + 6-DoF LeRobot 在线推理适配补丁
    └── scripts/
        ├── aloha_hdf5_to_lerobot_v3.py              # ALOHA HDF5 (30Hz) -> LeRobot v3 (20Hz, 自动裁尾) 转换脚本
        ├── rtc_sampler.py                           # H100 训练无关 RTC 软掩码流匹配前缀引导重绘器 (OT + VJP)
        ├── smoke_test_walloss05.py                  # H100 推理冒烟测试与显存/延迟基准脚本
        ├── run_aloha_train.sh                       # 单卡 H100 FSDP2 全量微调启动脚本
        └── run_aloha_serve.sh                       # WebSocket 推理服务启动脚本（端口 32195，支持 --stop-training）
```

---

## 二、ALOHA 三相机（关闭腰部相机）全套操作命令

当前采集配置：**仅启用 `camera_high`（顶视 D405）+ `camera_wrist_left`（左腕 D405）+ `camera_wrist_right`（右腕 D405）**，已关闭腰部 `camera_low`（D435F）与 GelSight 触觉，单条时长 **20 秒（`600 步 @ 30 Hz`）**，无 10 秒力矩释放等待。

### 1. 终端 1：启动 3 相机 Bringup（只需启动一次）
```bash
bash /home/jodell/aloha_data/parcel_sorting/start_bringup_parcel_threecam.sh
```

### 2. 终端 2：启动 30 秒三相机批量采集（`10` 可改为任意条数）
- **已拆下 GelSight 换普通指垫（★ 推荐，解锁右爪全闭合方便抓软袋）**：
  ```bash
  bash /home/jodell/aloha_data/parcel_sorting/record_parcel_threecam_30s.sh 10 -0.5169
  ```
- **若右爪仍装着 GelSight（保持 `-0.3129` 保护限位）**：
  ```bash
  bash /home/jodell/aloha_data/parcel_sorting/record_parcel_threecam_30s.sh 10
  ```
- 数据保存目录：`/home/jodell/aloha_data/parcel_barcode_threecam_v1/episode_*.hdf5`（自动记录 `outcomes.csv`）。

### 3. 终端 2：（可选）纯遥操作练手（不录数据，按 `Ctrl+C` 停止）
```bash
docker exec -it aloha_env_stable bash -lc 'source /opt/ros/humble/setup.bash && source /root/interbotix_ws/install/setup.bash && python3 /root/interbotix_ws/src/aloha/scripts/teleop.py -r aloha_stationary_threecam'
```

### 4. 终端 2：主臂 & 从臂安全复位休眠（采集停止后运行，保持 Bringup 开启）
```bash
# 主臂 + 从臂 4 条臂全部回休眠位（自动限位校验、夹爪不上电）
bash /home/jodell/aloha_data/tacaloha/sleep_single_gel.sh all

# 仅左右从臂回休眠位（主臂不动）
bash /home/jodell/aloha_data/tacaloha/sleep_single_gel.sh followers
```

### 5. 查看已采数量与标注结果
```bash
ls /home/jodell/aloha_data/parcel_barcode_threecam_v1/episode_*.hdf5 2>/dev/null | wc -l && cat /home/jodell/aloha_data/parcel_barcode_threecam_v1/outcomes.csv 2>/dev/null
```

---

## 三、H100 推理服务 + ALOHA 双臂真机一键部署命令

### 1. H100 终端：启动 `WALL-OSS-0.5` WebSocket 推理服务（端口 `32195`）
```bash
# 自动加载最新已完成保存的检查点（如 0_999 或 1_1999）
# 若后台训练仍在占用显存且希望立即用最新已保存检查点部署，加上 --stop-training
bash /home/jodell/wallx-parcel-sorting/scripts/run_aloha_serve.sh --stop-training
```

### 2. ALOHA 终端 1：确保三相机 Bringup 已启动
```bash
bash /home/jodell/aloha_data/parcel_sorting/start_bringup_parcel_threecam.sh
```

### 3. ALOHA 终端 2：先做零动作预检（`--dry-run --rtc`，不发任何电机指令）
```bash
# 同时验证同步首块推理 + 异步 RTC 前缀钉死精度，不给电机上力矩
bash /home/jodell/aloha_data/parcel_sorting/run_deploy_parcel.sh --dry-run --rtc
```

### 4. ALOHA 终端 2：两步走真机部署（同步初检 -> 异步 RTC 丝滑分拣）
```bash
# 第一步（同步初检 1~2 件）：确认抓取、翻面、悬停亮码与右爪放件方向无误
bash /home/jodell/aloha_data/parcel_sorting/run_deploy_parcel.sh

# 第二步（★ 主力推荐：开启 --rtc 异步双线程零停顿流式执行）
# 后台线程提前预取下一块 + H100 端软掩码流引导重绘（左右夹爪不掩码瞬时响应），消除块间卡顿
bash /home/jodell/aloha_data/parcel_sorting/run_deploy_parcel.sh --rtc

# 异步 RTC + 1.25x 提速冲刺（若追求最低延迟也可叠加 --rtc-fast 纯条件 OT 模式）：
bash /home/jodell/aloha_data/parcel_sorting/run_deploy_parcel.sh --rtc --speed-scale 1.25
```

---

## 四、H100 端 `WALL-OSS-0.5` 部署与实测基准（已完成）

已在 H100（`/home/jodell/wallx-parcel-sorting/`）完成隔离环境、权重下载（`SHA256` 校验通过）与 GPU 推理冒烟测试：

| 测试指标 | H100 实测值（BF16 + `flash_attn 2.8.3`） | 说明 |
| :--- | :--- | :--- |
| **底座模型** | `X-Square-Robot/wall-oss-0.5`（**`4.167 B`**） | Qwen2.5-VL + Flow-Matching 动作专家 |
| **动作空间对齐** | ALOHA 14-DoF 相对关节增量 + `action_padding: 12` = 26 维 | 零形状冲突，padding 不回传梯度 |
| **加载常驻显存** | **`7.84 GiB`**（Reserved `7.92 GiB`） | 加载耗时 `29.75 s` |
| **推理峰值显存（`448×448`）** | **`7.99 GiB`**（Reserved `8.12 GiB`） | 单张 16 GB 显卡即可部署，H100 可并发多臂 |
| **单动作块推理耗时（10 步 Flow）** | **`198.6 ms`**（**`5.0 chunks/s`**） | 单块输出 32 步（20 Hz 下覆盖 `1.6 s`） |

---

## 五、项目核心验收指标参考

| 验收项 | 目标指标 |
| :--- | :--- |
| 异形、挤压小件抓取成功率 | `≥ 95%`（初期 `≥ 85%` → 迭代至 `≥ 95%`） |
| 单件供件处理节拍 | `≤ 4.5 秒 / 件` |
| 自动化供件快件破损率 | `≤ 0.01%`（人工基准 `0.1%`） |
| 平均无故障连续运行时长 MTBF | `≥ 800 小时` |
| 系统对接能力 | 无缝接入邮政现有分拣管控平台（WCS/PLC） |
