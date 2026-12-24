# 运行说明

## 1. 环境配置

需要 Python 3.10+、PyTorch（含 Muon）、MuJoCo、MJWarp、Warp、NumPy、PyYAML；评测/导出按需安装 TensorBoard、ONNX、ONNX Runtime。

启动脚本按 `MIMIC_PYTHON` → `.venv/bin/python` → `python3` 的顺序查找环境：

```bash
export MIMIC_PYTHON=/path/to/venv/bin/python
```

## 2. 共享数据目录

本机训练使用 `/cloud/share/datasets/`。机器人 XML 和网格位于 `assets/`，原始动作位于 `Seed/`，机器人配置与控制参数位于 `train/config/`。Stage 1 已生成 `train/index.json` 和分片。

## 3. 运行命令

### 10 机型 MLP（默认）

在仓库根目录运行 `CUDA_VISIBLE_DEVICES=0 bash stage2/run.sh`。新训练默认使用 `/cloud/share/datasets/train/stage2_10r_mlp.yaml`。续训优先使用检查点配置，也可以通过 `--config` 指定配置。

以下 3 机型和 5 机型示例使用各自的打包数据。

### 3 机型（G1 / Roban / T800）

```bash
# Stage 1: 将原始 50 Hz 动作整理打包为训练分片（已有 data/seed/all_50hz/ 可跳过）
bash stage1/run.sh pack --output data/seed/all_50hz --shards 128 --workers 8

# Stage 2: 主训练（双卡）
CUDA_VISIBLE_DEVICES=0,1 bash stage2/run.sh --config stage2/config.yaml --output runs/stage2_run

# Stage 3: 基于 Stage 2 检查点续训（起身/抗推与恢复预测）
CUDA_VISIBLE_DEVICES=0,1 bash stage3/run.sh getup \
    --resume runs/stage2_run/checkpoints/iter_076000.pt \
    --output runs/stage3_a

CUDA_VISIBLE_DEVICES=0,1 bash stage3/run.sh forecast \
    --resume runs/stage3_a/checkpoint.pt \
    --output runs/stage3_b
```

### 5 机型（G1 / Roban / T800 / H2 / GR3）

```bash
# Stage 1: 打包 5 机分片（--reuse-packed 可硬链接复用已有 3 机分片，仅打包新增机型）
bash stage1/run.sh pack --config stage1/config_5robots.yaml \
    --output data/seed/all_50hz_5r \
    --reuse-packed data/seed/all_50hz/index.json \
    --shards 128 --workers 8

# Stage 2: 主训练（双卡，已默认启用每机 2048 环境与 FP16 主机缓存）
CUDA_VISIBLE_DEVICES=0,1 bash stage2/run.sh \
    --config stage2/config_5robots.yaml --output runs/stage2_5robots_run
```

### Stage 3 九机型四卡联合训练

使用九机型 Stage 2 的 88k 检查点，继承机器人顺序、环境数和模型配置。以下命令在 88k 立即启用强推，到 138k 结束。把 `CKPT` 设为输入检查点路径。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash stage2/run.sh \
    --config stage3/getup_9r_gpu.yaml --inherit-resume-config --resume "$CKPT" \
    --output "runs/getup9_$(date +%Y%m%d_%H%M%S)"
```

- `getup.robot_ids` 选择参与后训练的机型。未指定时沿用 Roban 单机型。若使用自定义 `robots` 列表，其顺序与规格应匹配输入检查点。
- `dataset.gpu_sharded` 要求一个完整的分片批次、FP16、按需正向运动学和现有的 `host_cache/<index SHA256>/float16/<robot>.npy`。每个进程加载全部机型，按排序后的分片编号连续分区。四卡分别持有 0–31、32–63、64–95、96–127 片，各约 12 GiB 原始 FP16 张量，另有根部特征、索引、仿真、回放和模型显存开销。
- 文件映射只用于启动上传。训练中在本卡取帧、采样和回放，四卡同步模型梯度。各分区独立按回报采样，采样概率在区内归一化。主存仍用于进程、元数据、系统文件缓存和检查点读写。
- 从本次 Stage 3 检查点恢复时保持四卡与机器人列表一致，换新的输出目录。检查点中的 `partition_sampler_stats` 按进程编号保存各分区采样状态。
- 用 `metrics.jsonl` 的 `robots.<机型>.lying_ratio`、`getup.pushes`、`getup.downward_pushes`、`getup.invalid_resets` 核对采集。各分区的动作数查看 `workers[].robots.<机型>.train_source_clips` 并求和。推力计数不代表起身成功率。

#### 训练加速和自检

`stage3/getup_9r_gpu.yaml` 默认启用 `training.fast_getup`，适用于当前分片、仅传感器观测、按机型归一化的九机型起身配置。关闭此项可回退到原来的逐机型观测和梯度检查点模式，降低显存需求。其他配置默认关闭。加速路径不支持 recovery forecast 或同时启用 torch.compile。

加速模式按关节树层级并行计算运动学，把共享关节空间的传感器观测合并处理。采集归一化的有效通道全部达到统计上限后，跳过冻结统计的跨卡同步。CUDA Graph 加速策略推理、奖励计算和训练前反向传播，采样索引、梯度同步和优化器更新仍逐次执行。随机噪声的抽样顺序可能不同，不能保证两种模式的训练轨迹逐位一致。

从仓库根目录运行下列自检。输入为本次训练生成的 `resolved_config.json`。

```bash
.venv/bin/python -m stage3.check_fast "$RUN/resolved_config.json" --cuda
```

比较吞吐时，使用相同起点和超参数，预热至少 25 轮。以 `metrics.jsonl` 两条记录的 `elapsed_seconds` 差值除以迭代数差值。检查 `joint_updates`、`w_updates`、`value_updates` 增量相同，同时检查所有机型的推力与异常重置数。第一个区间包含内核加载和图捕获，不能用于估算稳态吞吐。

以下命令比较两个权重的起身与抗推能力。起身评测按趴地、仰卧和侧躺分别统计 10 秒内连续站稳 15 帧的次数。抗推评测单独统计受推时直立、跌倒、跌倒后恢复跟踪的次数。

```bash
robots=()
for id in g1 roban t800 h2 gr3 g1_23dof h1 h1_2 booster_k1; do robots+=(--robot "$id"); done
.venv/bin/python -m multi_robot_mimic.eval_getup runs/getup_compare.json "$CKPT" "$NEW_CKPT" "${robots[@]}"
.venv/bin/python -m multi_robot_mimic.eval_push_recovery "$CKPT" "$NEW_CKPT" \
    --device cpu --speeds 0 3 5 7 --output runs/push_compare.json
```

## 4. 扩展至更多机型（如 10 机型）

Stage 1、Stage 2、基准评测与 ONNX 导出均原生支持任意机型数，无需修改 Python 代码：

1. 将新增机型的 MJCF 与网格放入 `/cloud/share/datasets/assets/<robot>/`，将重定向后的 50 Hz 动作目录放入`/cloud/share/datasets/Seed/<动作目录>/`。
2. 参照 `/cloud/share/datasets/train/config/t800.yaml`（`mjcf_armature`）或 `/cloud/share/datasets/train/config/h2.yaml`（`joint_pd`）新增 `/cloud/share/datasets/train/config/<id>.yaml`，并满足以下校验约束：
   - **`tracked` 顺序**：至少 14 个连杆，第 0 个必须是 `root_body`，前 14 个按固定顺序排（`root`, 左髋/膝/踝, 右髋/膝/踝, `torso`, 左肩/肘/腕, 右肩/肘/腕；头部可追加在后面），且 `torso`、`hands`（2 个）、`feet`（2 个）均须包含在 `tracked` 中。
   - **MJCF 关节**：第 0 个关节为绑定在 `root_body` 上的 `free` 关节，其余全部为受控 `hinge` 关节（不能含未驱动被动/手指关节），且每个受控关节满足 `pos="0 0 0"`、`qpos0 == 0`；使用 `control: mjcf_armature` 时须配置非零 `armature` 与 `actuatorfrcrange`。
   - **动作格式**：新增机型 `reference.format` 使用 `qpos_npz`（含 `qpos`、`robot_joint_names`/`joint_names`、`fps`）、`isaac_npz` 或 `robot_state`（`seed_csv` 仅限 `g1`），且打包后每个分片中每台机型至少包含 1 条动作（否则减小 `--shards`）。
3. 参照 `stage1/config_5robots.yaml` 新建打包配置，运行 Stage 1（可加 `--reuse-packed` 复用已打包机型）：
   ```bash
   bash stage1/run.sh pack --config stage1/config_10robots.yaml \
       --output data/seed/all_50hz_10r \
       --reuse-packed data/seed/all_50hz_5r/index.json \
       --shards 128 --workers 8
   ```
4. 参照 `stage2/config_5robots.yaml` 新建训练配置：
   - 按显存调整每台 `num_envs`（不少于卡数）；
   - 设置 `dataset.packed_index: data/seed/all_50hz_10r/index.json`；
   - 保持 `dataset.host_cache_dtype: float16`（需配合 `host_packed: true` 与 `cache_dtype: float16`），可将 CPU 共享 `host_cache` 体积减半（5 机约 29 GiB、10 机约 60 GiB）且与原有 FP16 取帧精度完全一致，避免内存不足触发读盘抖动；若主机可用内存仍装不下全量缓存，可关闭 `host_packed` 并调小 `shards_per_batch` 改用分批轮转。
5. Stage 3 用 `getup.robot_ids` 选择参与训练的机型，见第 3 节。

## 5. 评测与导出

```bash
# 基准评测
"$MIMIC_PYTHON" -m multi_robot_mimic.eval_seed runs/stage2_run \
    --device cpu --clip-list data/seed/benchmark_29.json --exclude-head-tracking --tracking-errors

# 导出 ONNX
"${MIMIC_ONNX_PYTHON:-$MIMIC_PYTHON}" -m multi_robot_mimic.export \
    runs/stage3_b/checkpoint.pt --output runs/stage3_b/onnx --deployment
```

第三方复用代码许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
