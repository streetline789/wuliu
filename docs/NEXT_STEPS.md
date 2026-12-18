# 接下来要做的完整步骤（Next Steps Roadmap）

当前已完成：
- ✅ H100 隔离环境（`torch 2.10+cu128` + `flash_attn 2.8.3` + `wall-x 1.1.0` + `lerobot 0.4.4`）
- ✅ `wall-oss-0.5`（`8.33 GB`）权重下载校验 + `Qwen2.5-VL-3B-Instruct` 处理器补齐 + H100 GPU 推理实测通过（`7.99 GiB` / `198.6 ms`）
- ✅ ALOHA 三相机采集与清洗完成：**77 条高质量轨迹**（`episode_0.hdf5 .. episode_76.hdf5`，100% 右爪统一放件，已裁除尾部静止帧并转换为 20 Hz LeRobot v3 共 `21,429` 帧）
- ✅ H100 FSDP2 低内存 BF16 检查点保存补丁（修复 LXD `80 GiB` CPU 内存上限）+ 6-DoF LeRobot 在线推理补丁验证通过，全量微调（`4.17B` 参数）正在后台运行
- ✅ ALOHA 双从臂自主分拣客户端（`deploy_parcel_walloss05.py` + `run_deploy_parcel.sh`，免密 SSH 隧道 + `--dry-run` 预检 + 多件循环）已就绪

以下是按执行顺序排列的 **6 个阶段行动清单**：

---

## Step 1：在 ALOHA 上采集首批三相机数据（目标：40–50 条高质量轨迹）

1. **台面准备**：
   - 撕掉整张白纸底衬，在黑桌上只用细胶带贴一个空心亮码框（避免白色软袋与白纸边缘融在一起）；
   - 确认右爪已拆下 GelSight 换回普通橡胶指垫。
2. **启动 Bringup 并先试采 2 条验货**：
   ```bash
   # 终端 1
   bash /home/jodell/aloha_data/parcel_sorting/start_bringup_parcel_threecam.sh

   # 终端 2（先试采 2 条检查 3 路画面和条码清晰度）
   bash /home/jodell/aloha_data/parcel_sorting/record_parcel_threecam_30s.sh 2 -0.5169
   ```
3. **批量采集 40–50 条（先单件轮流，再补双件）**：
   - **第一批 30–40 条（单件轮流）**：每次桌面放 1 个快递件，两个样件每 3–5 条交替采；每次开录前在桌面中心 ±10 cm 内随机换位置、转角度、揉出不同软袋折痕；初始条码面按 **朝下 ~50% / 朝侧或褶皱遮挡 ~30% / 已朝上 ~20%** 分布。
   - **操作节奏规范（30 秒内，完成后可带自动裁尾）**：
     - 看到面单已朝上：直接轻推摆正展平，**不要多余翻面**；
     - 看到面单朝下/被遮挡：用一致的双臂协同套路抓起翻面展平；
     - 放稳亮出条码后，**松爪并把双臂收回到中立位定格 1–2 秒**（既提供清晰完成态视觉信号，又防止下一条开录触发 `1.25 rad` 启动预检拦截）；
     - 15–20% 轨迹可自然包含小幅纠偏（标 `r`）；未完成/抓空的直接按 `d` 当场删掉。
   - **第二批 15–20 条（进阶，可选）**：桌面上同时放 2 个快递件，固定选件习惯（例如永远先抓最上方/最靠前那件）翻面亮码。

---

## Step 2：将 ALOHA 数据上传到 H100 并转换为 LeRobot v3 格式

1. **在 ALOHA 上将数据同步至 H100**（仅同步 `s` / `r` 成功轨迹或整个目录）：
   ```bash
   rsync -avP /home/jodell/aloha_data/parcel_barcode_threecam_v1/ \
     jodell@192.168.1.48:/home/jodell/wallx-parcel-sorting/data/raw_aloha_parcel_threecam_v1/
   ```
   *(若 H100 SSH 端口为 `10022`，加上 `-e "ssh -p 10022"`。)*

2. **在 H100 上转换为 LeRobot v3（30 Hz → 20 Hz）并计算归一化统计量**：
   ```bash
   # 1) HDF5 -> LeRobot v3（自动将 camera_high/wrist_left/wrist_right 映射为 faceImg/leftImg/rightImg）
   /home/jodell/wallx-parcel-sorting/.venv/bin/python \
     /home/jodell/wallx-parcel-sorting/scripts/aloha_hdf5_to_lerobot_v3.py \
     --input-dir /home/jodell/wallx-parcel-sorting/data/raw_aloha_parcel_threecam_v1 \
     --output-dir /home/jodell/wallx-parcel-sorting/data/aloha_parcel_lerobot_v3 \
     --fps 20 --src-fps 30 \
     --task "pick up the irregular parcel and flip it until the barcode faces up"

   # 2) 计算相对关节动作与状态归一化统计量 norm_stats.json
   cd /home/jodell/wallx-parcel-sorting/wall-x
   /home/jodell/wallx-parcel-sorting/.venv/bin/python scripts/compute_norm_stats.py \
     --train_config /home/jodell/wallx-parcel-sorting/configs/aloha_parcel_walloss05.yml \
     --data_root /home/jodell/wallx-parcel-sorting/data/aloha_parcel_lerobot_v3 \
     --output_path /home/jodell/wallx-parcel-sorting/data/aloha_parcel_norm_stats.json
   ```

---

## Step 3：单卡 H100 微调 `WALL-OSS-0.5` 与开环精度验收

1. **启动单卡 H100 FSDP 微调**：
   ```bash
   bash /home/jodell/wallx-parcel-sorting/scripts/run_aloha_train.sh
   ```
   - 监控 loss 收敛情况，建议在 `2000 / 4000 / 6000` 步附近挑选验证集表现最好的 checkpoint。
2. **离线开环评估（先不碰真机，检查动作预测贴合度）**：
   ```bash
   # 终端 A：在 H100 启动 WebSocket 服务
   bash /home/jodell/wallx-parcel-sorting/scripts/run_aloha_serve.sh \
     /home/jodell/wallx-parcel-sorting/checkpoints/aloha_parcel_walloss05_v1/<best_step>

   # 终端 B：用官方 draw_openloop_plot.py 对验证集轨迹画预测 vs 真值对比图
   cd /home/jodell/wallx-parcel-sorting/wall-x
   /home/jodell/wallx-parcel-sorting/.venv/bin/python scripts/draw_openloop_plot.py \
     --uri ws://127.0.0.1:32195 \
     --dataset-root /home/jodell/wallx-parcel-sorting/data/aloha_parcel_lerobot_v3 \
     --train-config /home/jodell/wallx-parcel-sorting/configs/aloha_parcel_walloss05.yml \
     --episode-indices 0,1,2 \
     --save-dir /home/jodell/wallx-parcel-sorting/logs/openloop_plots
   ```
   - 确认 14 维关节预测曲线贴合真值、无毛刺跳变、无 NaN 后再上真机。

---

## Step 4：ALOHA 真机 WebSocket 推理客户端（已完成，可直接运行）

1. **ALOHA 真机控制客户端（`aloha_collection/scripts/deploy_parcel_walloss05.py` & `run_deploy_parcel.sh`）**：
   - 仅控制双从臂 `follower_left` / `follower_right`（完全不触碰主臂），读取三路 `rgb8` 相机并修正 `RGB->BGR` 编码后经免密 SSH 隧道（`172.17.0.1:32195 -> H100:32195`）请求 `32×26` 动作块；
   - 精确还原 14 维绝对目标（6 轴相对关节增量叠加查询时刻 `qpos` + `[0, 1]` 归一化绝对夹爪），内置跨块线性平滑、逐关节步进限速、关节硬限位与右爪下限（`-0.5169`）保护；
   - 支持 `--dry-run` 零电机指令闭环预检、`--speed-scale` 动态倍速（夹爪开合时自动回落 `1.0x`）与按回车连续换件分拣。
2. **接入极简外环扫码硬闭环（防“假翻放行”）**：
   - 在顶视（或外接工业扫码枪）挂载轻量条码解码器（`zxing-cpp` / 扫码枪串口回调）；
   - 解码成功读出快递单号 → 立即判定“条码已亮出”，触发停止翻面与放件动作；若超时未扫出 → 自动继续由 `WALL-OSS-0.5` 翻面重试，超过最大重试次数则标记异常件。

---

## Step 5：实验室 Demo 评测与泛化迭代

1. **同分布测试（In-distribution）**：用采过数的 2 个快递件随机摆放 20 次，统计抓取成功率、亮码成功率与平均单件耗时。
2. **零样本测试（Zero-shot）**：拿 **3–5 个训练集从未见过的新快递件**（黑软袋、气泡袋、压扁纸盒、细长圆筒）直接测试泛化率；对高频失败形态补采 **10–20 条 Few-shot 数据**混训迭代。
3. **推理加速**：在 `run_aloha_serve.sh` 开启 `--enable-cuda-graph` 并对比 Flow 去噪步数（10 步 → 5–6 步）对延迟与精度的权衡，压低端到端响应时间。

---

## Step 6：第二阶段——换新工业机械臂产线落地 Checklist

1. **末端执行器升级**：换用 **吸夹一体复合末端（高速自适应电爪 + 中置波纹吸盘）**，支持**实时电流/夹持力闭环 + 真空负压检测**，同时攻克软袋/凹盒抓取率（`≥ 95%`）与破损率（`≤ 0.01%`）。
2. **机械臂本体与系统迁移**：换高速工业双臂后，**零改动 `wall-x` 框架与扫码外环**，仅需按新臂自由度修改 `h100_wallx/configs/aloha_parcel_walloss05.yml` 中的 `dof_config` 与 `agent_pos_config`（通过 `action_padding` 对齐 26 维），在新臂上采集规模化多品种快递数据微调即可上线。
3. **节拍与工业对接**：结合集中式推理服务器（单卡 H100 并发多工位）、导入缓冲皮带与邮政 WCS/PLC 编码器对接，向 **`≤ 4.5 秒/件`** 与 **`MTBF ≥ 800 小时`** 冲刺。
