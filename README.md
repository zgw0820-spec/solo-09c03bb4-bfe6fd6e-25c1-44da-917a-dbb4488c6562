# BN 统计重估服务（质检线换相机后的分类器校准）

质检线更换相机后特征分布漂移，需要用新画面特征重估分类器两层批归一化（BN）的
统计量。服务基于 **FastAPI + NumPy**，模型权重固定，只更新 BN 统计。

## 网络结构与校准语义

```
特征 x (N,8) → BN1 → ReLU → BN2 → 固定线性头 (8→3) → logits
```

- 权重（两层的 γ/β 与线性头）由固定随机种子生成，进程内只读，校准永不修改。
- 每层用**全部样本**计算该层**归一化前输入**的逐通道均值与**总体方差**
  （ddof=0，流式 `sum`/`sumsq` 累加，`var = E[x²] − mean²`，float64）。
- 第二层的输入 = 用**第一层新统计**做 BN1 前向 + ReLU 后的激活（第二遍重算）。
- 版本号从 1 开始；校准中推理照常返回旧版；两层新统计在 `StatsStore.commit`
  的一把锁内同时替换并升版号——只有整轮成功才生效，失败不提交任何一层。

## 内存额度模型

- 环境变量 `MAX_ACTIVATION_ROWS`：内存中同时留存的**激活行数**硬上限
  （compose 中故意设小为 64，便于演示整批放不下的场景）。
- `ActivationLedger` 对每次二维激活块（行×通道）记账，超限直接抛错；
  **计算过程中的临时激活同样占额度**（如平方缓冲 `sq = chunk*chunk`）。
- 分块行数 `chunk_rows = (额度 − 8) // 3`：第二遍峰值同时持有 3 个块
  （输入块 + BN1 输出块 + 平方临时块），第一遍 2 个块，落盘 1 个块；
  预留 8 行给固定数量的逐通道向量（均值/方差/累加器，不视为激活）。
- 放不下的整批特征：按 `chunk_rows` 分片写入会话临时目录的 `.npy`
  （`open_memmap`），之后用 `mmap` 分块读回统计，整批从不驻留内存。
  写入字节数累计为 `temp_file_bytes`，会话结束（成功/失败/中止）即清理。

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 |
| GET | `/model` | 当前版号、两层统计、额度配置 |
| POST | `/infer` | 推理，回包含 `version`、`logits`、`predictions`（分块前向） |
| POST | `/calibration/start` | 开启校准轮（同时只允许一轮，否则 409） |
| POST | `/calibration/{sid}/batches` | 提交一批特征（可多次） |
| POST | `/calibration/{sid}/finalize` | 结算并原子提交；`fail_after_layer1` 为演示用故障注入 |
| POST | `/calibration/{sid}/abort` | 中止并清理 |
| GET | `/calibration/{sid}` | 会话状态（含已结束会话） |

`finalize` 成功回包：`version`、`layer1/layer2` 新统计（mean/var）、
`peak_activation_rows`（激活峰值行数）、`layer1_computed_rows`
（首层实际计算行数）、`temp_file_bytes`（临时文件写入字节数）。

## 启动

```bash
docker compose up -d --build     # 额度 64 行，端口 8000
./scripts/demo.sh                # 完整 API 演示（场景 A + B）
python3 tests/selftest.py        # 进程内自测（42 项断言）
```

本地不起容器时等价命令：`MAX_ACTIVATION_ROWS=64 TEMP_DIR=/tmp/bn_calib_tmp uvicorn app.main:app`

## 演示说明（scripts/demo.sh）

- **场景 A（整批激活放不下）**：额度 64 行、分块 18 行，连续上传 3 批 ×
  150 行（共 450 行 ≫ 64）。每批分片落盘后流式累加；上传间隙调 `/infer`
  可见仍返回旧版号。`finalize` 后两层统计一起生效，版号 +1。
- **场景 B（首层算完后失败）**：新一轮上传 1 批后以
  `{"fail_after_layer1": true}` 结算，在第一层统计算完、提交之前注入故障
  → HTTP 500，不提交任何一层；随后 `/model` 与 `/infer` 仍是上一版号，
  logits 与故障前完全一致；临时文件已清理，会话状态可查（`failed`）。

## 实测结果（本环境实跑，非推断）

自测 `python3 tests/selftest.py`：**42/42 通过**，要点：

- 分块流式统计与暴力 NumPy 全量计算一致（rtol=1e-10）：两层 mean、
  总体方差、以及"第二层输入用第一层新统计 + ReLU"的语义均逐元素吻合。
- 峰值激活行数 = 3 × chunk_rows ≤ 额度；首层实际计算行数 = 全部样本数。
- 临时文件字节数 = Σ(128 字节 npy 头 + 行数×8×8)；结算/失败后临时目录为空。
- 校准中推理返回旧版号；注入故障后版号不变、logits 与故障前逐位一致。

`MAX_ACTIVATION_ROWS=64` 实跑 demo（3×150=450 行）：

- 上传阶段峰值 36 行（2 块 × 18），finalize 峰值 **54 行**（3 块 × 18）≤ 64；
- `layer1_computed_rows = 450`（每样本恰好过一次首层前向）；
- `temp_file_bytes = 29184`（3 × 9728）；版号 1 → 2；
- 故障轮：HTTP 500 `"nothing committed"`，`/model`、`/infer` 保持版号 2，
  推理 logits 与故障前完全相同，临时目录清空。

## 未完成 / 边界说明

- **本环境无 Docker 守护进程**，`docker compose up` 未实跑；Dockerfile /
  compose 已静态核对（YAML 解析、路径与启动命令和本地实测命令一致），
  应用用与容器完全相同的环境变量和启动命令直接验证过。
- 内存额度只统计服务内部物化的 NumPy 激活块；请求 JSON 解析（Python
  列表）属传输层开销，不计入激活行数（README 明示的边界）。
- 方差用 `E[x²]−mean²` 单遍累加，float64 下对演示规模足够；极端量纲场景
  可换 Welford 两趟算法（会多一趟 IO）。
- 单实例设计：同时只允许一轮校准；多副本部署需把会话/统计移到共享存储。
- 故障注入开关 `fail_after_layer1` 是演示接口，生产应移除或加鉴权。
