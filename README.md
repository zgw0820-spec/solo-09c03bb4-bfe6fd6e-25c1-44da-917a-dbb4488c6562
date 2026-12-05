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
- **单进程一份 `SharedActivationQuota`**：校准上传、结算（finalize）和
  `/infer` 全部从同一个额度取块，输入块、中间激活块（如平方缓冲
  `sq = chunk*chunk`）和落盘临时块都按原口径计入行数。
- 分块行数 `chunk_rows = (额度 − 8) // 3`：第二遍峰值同时持有 3 个块
  （输入块 + BN1 输出块 + 平方临时块），第一遍 2 个块，落盘 1 个块；
  预留 8 行给固定数量的逐通道向量（均值/方差/累加器，不视为激活）。
  `chunk_rows` 是**单边运行时的原分块大小**：只有一边在算时，取块直接
  拿到 `chunk_rows` 行（下文的取块/归还即以 `factor × 行数` 记账，
  factor 就是该运算同时持有的块数：1/2/3）。
- **争用时也先算小块**：每次取块实际授予
  `min(所需行数, 剩余额度 // factor)`。只要还够一行就立刻给，不再
  按整块卡住——一边在算时，另一边拿到的可能是几行的小块，循环多跑几次
  即可，既不超限也不报错。
- **连一行都不够才等**：请求按到达顺序（FIFO 票据）排队，先到者优先；
  额度一释放就唤醒等待者并重新计算可授予行数。持续争用时两边按到达
  顺序轮流拿到额度，不会出现一边长期饥饿。
- **每块算完或出错都归还**：取块用上下文管理器包住，异常路径同样在
  `finally` 里归还，失败的上传/推理不会漏掉已授予的行数。
- **已接单的推理用接单时的统计**：`/infer` 一开始就快照
  `(version, stats)`；即使请求在计算途中校准提交了新版本，该请求仍用
  接单时的统计返回，回包中的 `version` 与 logits 不会混用两个版本。
- 放不下的整批特征：按授予的行数分片写入会话临时目录的 `.npy`
  （`open_memmap`），之后用 `mmap` 分块读回统计，整批从不驻留内存。
  写入字节数累计为 `temp_file_bytes`，会话结束（成功/失败/中止）即清理。

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 |
| GET | `/model` | 当前版号、两层统计、额度配置，以及共享额度的当前值/峰值（`shared_activation`） |
| POST | `/infer` | 推理，回包含 `version`、`logits`、`predictions`（分块前向） |
| POST | `/calibration/start` | 开启校准轮（同时只允许一轮，否则 409） |
| POST | `/calibration/{sid}/batches` | 提交一批特征（可多次） |
| POST | `/calibration/{sid}/finalize` | 结算并原子提交；`fail_after_layer1` 为演示用故障注入 |
| POST | `/calibration/{sid}/abort` | 中止并清理 |
| GET | `/calibration/{sid}` | 会话状态（含已结束会话） |

`/model` 的 `shared_activation` 是单进程共享额度的实时快照：

```json
"shared_activation": {
  "max_rows": 64,        // 硬上限（= MAX_ACTIVATION_ROWS）
  "current_rows": 0,     // 此刻仍被占用的激活行数（所有边合计）
  "peak_rows": 63,       // 进程启动以来的峰值占用
  "grants": 15976,       // 累计取块次数
  "partial_grants": 524, // 其中小于原分块大小的“小块”次数（争用证据）
  "waits": 0             // 因连一行都放不下而等待的次数
}
```

`finalize` 成功回包：`version`、`layer1/layer2` 新统计（mean/var）、
`peak_activation_rows`（激活峰值行数）、`layer1_computed_rows`
（首层实际计算行数）、`temp_file_bytes`（临时文件写入字节数）。
以上字段含义与改动前一致；`peak_activation_rows` 记录该轮校准自身取到的
最大块行数，`/model` 的 `shared_activation` 则是整个进程的共享占用。

## 启动

```bash
docker compose up -d --build     # 额度 64 行，端口 8000
./scripts/demo.sh                # 场景 A + B：整批放不下 / 首层后故障
python3 scripts/concurrency_demo.py   # 场景 C + D：并发取块 / 出错后继续
python3 tests/selftest.py        # 进程内自测（63 项断言）
```

本地不起容器时等价命令：`MAX_ACTIVATION_ROWS=64 TEMP_DIR=/tmp/bn_calib_tmp uvicorn app.main:app`。
`scripts/` 下三个脚本依赖 numpy、直接用 `python3` 跑；若环境没有 numpy，
可先装到用户目录或改用装有依赖的虚拟环境
（`python3 scripts/concurrency_demo.py http://127.0.0.1:8000` 还可指定地址）。

## API 示例

完整演示脚本见 `scripts/demo.sh`（A/B）和 `scripts/concurrency_demo.py`
（C/D），核心调用如下（服务在 `http://127.0.0.1:8000`）：

```bash
# 健康检查 / 查看当前版号与共享额度当前值、峰值
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/model | python3 -m json.tool

# 推理（校准期间照常出分，回包为接单时版本）
curl -s -X POST http://127.0.0.1:8000/infer \
  -H 'Content-Type: application/json' \
  -d '{"features": [[2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8]]}'

# 校准：开始 → 分批上传 → 结算
SID=$(curl -s -X POST http://127.0.0.1:8000/calibration/start \
      | python3 -c 'import json,sys; print(json.load(sys.stdin)["session_id"])')
python3 scripts/gen_batch.py 150 2.5 1 > /tmp/batch1.json
curl -s -X POST "http://127.0.0.1:8000/calibration/$SID/batches" \
  -H 'Content-Type: application/json' --data @/tmp/batch1.json
curl -s -X POST "http://127.0.0.1:8000/calibration/$SID/finalize" \
  -H 'Content-Type: application/json' -d '{"fail_after_layer1": false}'
```

`scripts/concurrency_demo.py` 实际并发地跑“3000 行大分批上传 + 16 路 4000 行推理”，
可从 `/model` 的 `partial_grants` 看到争用时下发过小块；随后故意上传
含 NaN 的一批（HTTP 409），确认额度回到 0、同一会话可继续上传、推理
照常返回（出错后继续处理）。

## 演示说明（scripts/demo.sh）

- **场景 A（整批激活放不下）**：额度 64 行、分块 18 行，连续上传 3 批 ×
  150 行（共 450 行 ≫ 64）。每批分片落盘后流式累加；上传间隙调 `/infer`
  可见仍返回旧版号。`finalize` 后两层统计一起生效，版号 +1。
- **场景 B（首层算完后失败）**：新一轮上传 1 批后以
  `{"fail_after_layer1": true}` 结算，在第一层统计算完、提交之前注入故障
  → HTTP 500，不提交任何一层；随后 `/model` 与 `/infer` 仍是上一版号，
  logits 与故障前完全一致；临时文件已清理，会话状态可查（`failed`）。

`scripts/concurrency_demo.py`（场景 C/D，需要服务在运行）：

- **场景 C（并发取块）**：一个 3000 行批次上传与 16 路 4000 行推理同时进行；两边
  都从同一个 64 行额度取块，全部成功返回，`/model` 显示 `peak_rows ≤ 64`
  且 `partial_grants > 0`（争用时拿到小块）。
- **场景 D（出错后继续）**：上传一批含 NaN 的特征，请求在已取得若干行
  额度之后报 409；随后 `/model` 的 `current_rows` 为 0，同一会话继续
  上传、推理均正常，证明额度在异常路径上也归还了。

## 实测结果（本环境实跑，非推断）

自测 `python3 tests/selftest.py`：**63/63 通过**，要点：

- 分块流式统计与暴力 NumPy 全量计算一致（rtol=1e-10）：两层 mean、
  总体方差、以及"第二层输入用第一层新统计 + ReLU"的语义均逐元素吻合。
- 峰值激活行数 = 3 × chunk_rows ≤ 额度；首层实际计算行数 = 全部样本数。
- 临时文件字节数 = Σ(128 字节 npy 头 + 行数×8×8)；结算/失败后临时目录为空。
- 校准中推理返回旧版号；注入故障后版号不变、logits 与故障前逐位一致。
- 共享额度：单边取到原分块大小；一边占满后另一边拿到小块
  （`1 ≤ 行数 < chunk_rows`）；额度连一行都不够时等待、释放后被唤醒；
  上传/推理出错后 `current_rows` 回落 0；已接单推理在提交落地后仍回
  接单时版本且 logits 与提交前一致。

`MAX_ACTIVATION_ROWS=64` 实跑 demo（3×150=450 行）：

- 上传阶段峰值 36 行（2 块 × 18），finalize 峰值 **54 行**（3 块 × 18）≤ 64；
- `layer1_computed_rows = 450`（每样本恰好过一次首层前向）；
- `temp_file_bytes = 29184`（3 × 9728）；版号 1 → 2；
- 故障轮：HTTP 500 `"nothing committed"`，`/model`、`/infer` 保持版号 2，
  推理 logits 与故障前完全相同，临时目录清空。

共享额度实跑（uvicorn 单进程、`MAX_ACTIVATION_ROWS=64`、chunk_rows=18）：

- `python3 scripts/concurrency_demo.py http://127.0.0.1:8000`（compose 同端口）：
  3000 行上传与 16 路 4000 行推理并发，全部 200、版本一致；
  `shared_activation` 收尾 `current_rows=0`、`peak_rows=63 ≤ 64`、
  `partial_grants=361~593`、`waits=1~2`（既有小块下发，也确实排过等待）；
- 含 NaN 的 200 行批次回 409 后额度回 0，同会话继续上传 40 行成功、
  `/infer` 仍 200，`abort` 正常；
- 40000 行上传 + 24 路 2500 行推理：全部 200，峰值 63 ≤ 64，
  `current_rows=0`；
- 自测里单线程构造的“占满额度”场景：等待方确实阻塞，释放后被唤醒，
  `waits` 计数递增（见 63 项自测中的 44–46 项）。

## 未完成 / 边界说明

- **本环境无 Docker 守护进程，也无运行容器的权限**（无 `docker` 命令、
  无 `/var/run/docker.sock`、无 CAP_SYS_ADMIN，`unshare` 被拒绝），
  `docker compose up` 无法在本环境实跑。已用静态 Compose 二进制执行
  `docker-compose config` 校验通过（服务名 `api`、端口 8000、环境变量
  `MAX_ACTIVATION_ROWS=64`）；应用以与容器完全相同的环境变量和启动命令
  （`uvicorn app.main:app --host 0.0.0.0 --port 8000`）在本地实跑验证。
- 内存额度只统计服务内部物化的 NumPy 激活块；请求 JSON 解析（Python
  列表）属传输层开销，不计入激活行数（README 明示的边界）。
- 方差用 `E[x²]−mean²` 单遍累加，float64 下对演示规模足够；极端量纲场景
  可换 Welford 两趟算法（会多一趟 IO）。
- 单实例设计：同时只允许一轮校准；多副本部署需把会话/统计移到共享存储。
  共享额度是进程内的，跨进程（多 worker）不共享。
- 故障注入开关 `fail_after_layer1` 是演示接口，生产应移除或加鉴权。
