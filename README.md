# Geo-ADMM-RL

**Structure-Aligned Equivariant Graph Transformer Reinforcement Learning with a Distributed MPC-ADMM Continuous-Time Safety Layer for Heterogeneous Multi-Aircraft Conflict Resolution**

[![Frozen Dev 0.05s](https://img.shields.io/badge/Frozen_Dev_0.05s-99.86%25_(719%2F720%2C_0_Col)-10b981)](#核心实验结果v61--s62-20-cell-与盲测-ood-全量实测)
[![Pure RL Raw](https://img.shields.io/badge/Pure_RL_(admm--k%3D0)-94.44%25_(dev--61231_96.94%25)-0ea5e9)](#核心实验结果v61--s62-20-cell-与盲测-ood-全量实测)
[![Blind OOD S6.2](https://img.shields.io/badge/Blind_OOD_(91001--91003)-97.60%25_(99.12%25_Col--Free)-38bdf8)](#tier-2b-全新盲测-ood-汇总未见种子-91001910031584-架)
[![Scenarios & Fleet](https://img.shields.io/badge/Airspace-15_Scenarios_%C2%B7_9_ICAO_Types-8b5cf6)](#复杂空域场景15-类与异构机型9-种-icao)
[![Tests](https://img.shields.io/badge/Regression_Tests-123%2F123_Passed-6366f1)](#快速开始)
[![BlueSky Accelerator](https://img.shields.io/badge/Simulator-bluesky--for--rl_(Plan_A_%2F_B)-f59e0b)](https://github.com/Reek12138/bluesky-for-rl)

> **交互式技术报告（推荐零基础先看）**：直接打开 [**`docs/v6-technical-report.html`**](docs/v6-technical-report.html)（含 15 场景 HTML5 Canvas 动态空域模拟器、9 机型性能图谱、v5 网络与 S6.2 护盾拆解、7 项训练损失解剖器与 20-Cell 交互式评测看板）；原 v1.1 研究生级数学推导与 Exp 1–6 论文闭合报告见 [**`docs/index.html`**](docs/index.html)。
>
> **AI Agents / 复现指南**：如需一步步复现本仓库的推理评测、多尺度基准与训练流程，请阅读 [**`AGENTS.md`**](AGENTS.md)。

---

## 目录

- [最新版本亮点（v6.1 + S6.2 · 2026-11-30）](#最新版本亮点v61--s62--2026-11-30)
- [动态场景展示与交互式技术报告](#动态场景展示与交互式技术报告)
- [核心思想与系统架构（v5 GraphFormer + S6.2 词典序护盾）](#核心思想与系统架构v5-graphformer--s62-词典序护盾)
- [复杂空域场景（15 类）与异构机型（9 种 ICAO）](#复杂空域场景15-类与异构机型9-种-icao)
- [核心实验结果（v6.1 + S6.2 · 20-Cell 与盲测 OOD 全量实测）](#核心实验结果v61--s62-20-cell-与盲测-ood-全量实测)
- [历史闭合基准：v1 / v1.1 论文 Exp 1–6 全矩阵（182/182 SHA-256 审计）](#历史闭合基准v1--v11-论文-exp-16-全矩阵182182-sha-256-审计)
- [BlueSky 双引擎加速实测](#bluesky-双引擎加速实测)
- [仓库结构](#仓库结构)
- [快速开始](#快速开始)

---

## 最新版本亮点（v6.1 + S6.2 · 2026-11-30）

在严格锁定 **单卡 1-PPU（PPU-ZW810E）算力预算** 与 **原生 BlueSky `dt = 0.05 s` 逐帧物理判定** 的前提下，本仓库已完成从 `v1 (3.38M)` 到 **`v6.1 + S6.2 (6.04M)`** 的全链路升级，并完成 **20 项压力与盲测 OOD（每模型 6,768 架次、4 模型合计 27,072 架次原生 0.05 s 评测）** 与 4 项防 Hack 审计（完整结构化数据见 [`reports/v61_s62_benchmark_summary.json`](reports/v61_s62_benchmark_summary.json)）：

1. **纯 RL 零护盾（`admm-k = 0`）自主避碰突破性跃升**：
   - 双开发面板（720 架）纯 RL 到达率从 `v1` 的 `59.44% (c=292)` 提升至 **`v6.1-Soup-40-60` 的 `94.44% (680/720, c=38, e=1)`**（碰撞数下降 **7.7×**），其中 `dev-61231` 单面板创下 **`349/360 (96.94%, c=10, e=0)`** 历史最高纪录（相对 `v1` 碰撞下降 **~14.5×**）。
   - 全新未见盲测 OOD（`91001–91003`，1,344 架）纯 RL 零护盾：`v6.1a@8k` 达到 **`81.32%`**（`v5.1a@8k` `81.40%`），大幅领先 `v4.11c@2k` 的 `69.27%`（**+12.1 pp**），且在 36 机超密、24 机异构、未见四发重型机 `0B744` Raw 均居第一。
2. **冻结门禁（零改动安全层）接近 100% 且 0 碰撞**：
   - `v6.1a@6k` 达到 **`719/720 (99.86%, c=0, e=1, u=0)`**；
   - **`v6.1a@8k`** 同时满足 **`718/720 (99.72%, c=0/720)`**、**4/4 原生反事实 Critic Q 排序** (`[+6.73, +0.41, +15.10, +9.63]`) 与 **256 状态精确镜像等变误差 `0.0`**。
3. **全新未见盲测 OOD（`91001–91003`）综合鲁棒性大幅提升**：
   - 在 5 项盲测汇总（`1,584` 架）上，**`v6.1a@8k + S6.2`** 达到 **`1,546/1,584 (97.60%, 99.12% 零碰撞, c=14)`**：
     - 超出训练上限 1.5× 的 **36 机超密空域**：**`422/432 (97.69%, 99.07% 零碰撞)`**（全模型第 1）；
     - **75 km / 200 s 远感知 28 机**：**`327/336 (97.32%, 99.40% 零碰撞)`**（全模型第 1）；
     - **40% 丢包 + 24 s 低频通信 20 机**：**`238/240 (99.17%, 0 碰撞)`**；
     - 相比 `v5.1a@8k`，盲测越界直接减半（`38 → 19`）、动作代价下降 `4–17` 点。
4. **严格防 Hack 与数据卫生**：
   - 正式 Holdout（`12001–12005`）在整个 `v2–v6` 迭代期间保持 **100% 封存未触碰**；
   - 关闭 RL 输出的热启动参数（`--cold-start-admm`）后所有模型在 `dev-61231` 的到达率与碰撞数均显著恶化，实证 RL 学到的 ADMM 协调热启动真实有效，并非安全层单方面兜底。

---

## 动态场景展示与交互式技术报告

### 1. 六航路 12 机高密度交叉（关闭投影 vs. Geo-ADMM 3D 安全层）

![Six-Route 12-Aircraft 3D Conflict Resolution Comparison](assets/crossing6_3d_comparison.gif)

### 2. 近对头航路（Hold 基线碰撞 vs. Geo-ADMM 3D 对称分层）

![Head-On 3D Vertical Layer Split Comparison](assets/headon_3d_comparison.gif)

### 交互式技术报告与逐帧回放（`docs/`）

本仓库 [`docs/`](docs/) 目录包含可直接通过浏览器或 GitHub Pages 打开的独立 HTML 页面：

| 页面 | 内容说明 |
| --- | --- |
| [**`docs/v6-technical-report.html`**](docs/v6-technical-report.html) | **🆕 v6.1 + S6.2 零基础完整交互式技术报告（支持明/暗主题切换）**：内置 **15 场景动态空域 Canvas 模拟器**、**9 机型 ICAO 性能表**、v5 GraphFormer + S6.2 护盾结构图、7 项训练损失解剖器、v6.1a 训练曲线与 **20-Cell 交互式评测看板** |
| [**`docs/index.html`**](docs/index.html) | **v1.1 研究生级数学原理与 Exp 1–6 论文闭合报告**：系统推导 RSTD 禁行区间、分布式 ADMM、B737 `0.05 s` 垂向惯性与零通信 MPC，内置 RSTD 计算器与通信降频控制台 |
| [**`docs/interactive-3d-demo.html`**](docs/interactive-3d-demo.html) | **交互式 3D 空域可视化沙盒**：支持鼠标拖拽旋转 3D 视角、切换场景并实时对比开关投影与 ADMM 轮数 |
| [**`docs/geo-admm-crossing6-projection-replay.html`**](docs/geo-admm-crossing6-projection-replay.html) | **真实原生 BlueSky `0.05 s` 六航路回放**：同一随机种子下开/关 Geo-ADMM 投影的逐帧轨迹与间距曲线 |
| [**`docs/six-route-conflict-replay.html`**](docs/six-route-conflict-replay.html) | **真实原生 BlueSky 六航路冲突复现**：无保护冲突演化过程与时间窗诊断 |

---

## 核心思想与系统架构（v5 GraphFormer + S6.2 词典序护盾）

```mermaid
flowchart LR
    A["BlueSky Airspace<br/>(Native 0.05s / GPU Plan B<br/>15 Scenarios · 9 ICAO Types)"] --> B["Multi-Scale Conflict Graph<br/>24D Node + 18D Edge<br/>35 / 50 / 65 / 75 km Range"]
    B --> C["v5 Mirror-Equivariant GraphFormer<br/>6.04M Actor · 4 Layers · Width 256<br/>Global + Vertical + Horizontal Context<br/>Maneuver-Clearance Head"]
    C --> D["Sparse 4-Mode SC-MoE Actor<br/>Hold / Speed / Alt / Heading<br/>(Exact Mirror Error = 0.0)"]
    C --> E["Even-Symmetric ADMM Warm-Start<br/>(dual, rho, mobility)"]
    D --> F["S6.2 Lexicographic Safety Shield<br/>1) Collision/CPA Priority (K=2+2)<br/>2) Exact 0.05s Vertical Layer Search<br/>3) Symmetric Colinear Escape + Wall Tie-Break<br/>4) Isolated Zero-pf LNAV Recovery"]
    E --> F
    F --> G["Safe 3D Commands<br/>(CAS / Altitude / Heading)"]
    G --> A
    B -.-> H["Twin GraphFormer Critics (6.89M)<br/>24-Step Return + Calibrated Raw Collision Head<br/>7-Term Coordinated Loss (Plan B 1-PPU)"]
    F -.-> H
```

### 关键架构与训练升级（`v1 → v5/v6.1 + S6.2`）

1. **v5 精确镜像等变 GraphFormer（`models/graphformer.py`）**：
   - Actor 参数量从 `v1` 的 `3,381,033 (3.38M)` 升级至 **`6,038,036 (6.04M)`**（TwinCritic `6,892,594`），包含 4 层 Edge-Biased Transformer + `global_context` + `vertical_context` + `horizontal_context` + `decoupled_altitude` + `policy_refinement` + **`maneuver_clearance`**（显式预测 4 种离散模式及机动余量）。
   - `--equivariant-actor` 在前向做正反镜像奇偶对称聚合，256 个冻结原生状态实测 **最大镜像误差严格为 `0.0`**。
2. **S6.2 词典序几何安全护盾（`envs/bluesky_safety.py`, `eval/admm_gap_mpc.py`）**：
   - 在保持 `0.05 s` B737 精确垂向加速模型（`4.1 μm` 对齐，`6 m` 裕度，`10 m` 三机预留）基础上，加入 **垂直饱和时的对称水平逃逸** 与 **严格词典序走廊护栏**：先保 0 碰撞 / 最大化最近会遇距离（CPA），仅在安全等价时以走廊墙距离作镜像等变决胜；对无冲突孤立偏航机引入零预测失效（zero-pf）LNAV 平滑回航。
3. **v6.1 协同训练范式（`train/td3.py`, `train/bluesky_td3.py`）**：
   - **双引擎分工**：Plan B（PyTorch GPU 向量化物理，单卡 PPU 并行 `512` 空域）负责高吞吐 RL 训练，原生 BlueSky `dt = 0.05 s` 负责全部门禁与正式评测。
   - **7 项协同损失**：24 步多步 Q 回报（`--actor-q-weight`）+ 校准多步原始碰撞 Critic（`--raw-collision-critic`）+ 平衡式 S6.1/ADMM 蒸馏（`--distill-heading-escape`, `--projection-hold-fraction`）+ 多邻域连续时间风险（`--actor-dense-risk`, `--actor-overlap-risk`）+ 安全空域低成本正则（`--safe-hold-weight`）+ 光滑走廊墙势垒（`--corridor-barrier-weight`）+ ADMM 协调头端到端更新。
   - **域随机化与线性盆地 Model-Soup**：`universal_mixture`（65% 核心 6 族 + 35% 扩展复杂空域）+ `mixed_curriculum`（8 机型混飞，刻意留出重型四发 `0B744` 用于盲测）+ 多感知距离随机化（`35–65 km`）；对 `v5.1a@8k` 与 `v6.1a@8k` 做无额外算力线性权重融合得到 `v6.1-Soup-40-60`。

---

## 复杂空域场景（15 类）与异构机型（9 种 ICAO）

### 15 类命名空域场景（`envs/bluesky_traffic.py`）

- **6 类核心基准族（Core 6）**：`crossing3`（三向交叉）、`crossing4`（四向正交交叉）、`crossing6`（六向星型高密交叉）、`head_on`（同层高速正面对头）、`yaw_plus15`（+15° 初始偏航）、`yaw_minus15`（−15° 镜像偏航）。
- **9 类扩展复杂空域（Extended 9）**：`crossing8`（八向超密交叉）、`merge_funnel`（终端区四向汇流漏斗）、`corridor_overtake`（双向窄道快慢机超车）、`multi_hotspot`（双热点级联冲突）、`ring_cw` / `ring_ccw`（顺/逆时针切向环流对偶）、`bottleneck_alt2`（双高度层容量枯竭瓶颈）、`gust_yaw_mixed`（±10°~±22° 强阵风随机大偏航）、`complex_airspace`（汇流 + 超车 + 阵风三合一复合扇区）。
- **3 类零样本超密外推拓扑（Held Topologies）**：`crossing13`、`crossing15`、`crossing17`。

### 9 种真实 ICAO 异构机型（`envs/bluesky_fleet.py`）

| ICAO 机型 | 类别 | 巡航 CAS (kt) | 调速区间 (kt) | 最大加速度 (`m/s²`) | 爬升率 默认/最大 (`m/s`) | 坡度 (°) | 训练/盲测定位 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| `B737` | 经典窄体（Legacy） | 235–265 | 180–340 | 2.00 | 7.62 / 12.7 | 25° | 核心基准 & `mixed_curriculum` |
| `B738` | 现代窄体 | 235–265 | 185–340 | 1.80 | 7.62 / 12.7 | 25° | `mixed_commercial` / `mixed_full` |
| `A320` | 现代窄体 | 232–262 | 185–340 | 1.70 | 7.50 / 12.5 | 25° | `mixed_commercial` / `mixed_full` |
| `B772` | 远程宽体 | 260–288 | 205–340 | 1.35 | 6.35 / 10.5 | 22° | `mixed_commercial` / `mixed_full` |
| `A333` | 远程宽体 | 256–284 | 200–330 | 1.40 | 6.50 / 10.8 | 22° | `mixed_commercial` / `mixed_curriculum` |
| **`0B744`** | **四发重型宽体** | **265–292** | **210–340** | **1.25** | **5.85 / 9.8** | **20°** | **严格保留作未见机型盲测 OOD** |
| `E190` | 支线喷气 | 222–248 | 175–320 | 2.10 | 8.50 / 13.5 | 27° | `mixed_commercial` / `mixed_full` |
| `C550` | 高机动公务机 | 205–232 | 165–285 | 2.35 | 9.00 / 14.0 | 28° | `mixed_full` / `mixed_curriculum` |
| `DH8D` | 低速涡桨支线 | 192–215 | 155–250 | 1.50 | 5.60 / 9.5 | 25° | `mixed_full` / `mixed_curriculum` |

---

## 核心实验结果（v6.1 + S6.2 · 20-Cell 与盲测 OOD 全量实测）

> **统一原生判定口径**：关闭 fast 模式，固定原生 BlueSky `bs.sim.step()`、`dt = 0.05 s` 逐帧事件扫描、控制周期 `6 s`；水平 `< 5 km` 且垂直 `< 300 ft (91.44 m)` 判为碰撞；距目标 `< 5 km` 判为到达；横向偏航 `> 20 km` 判为越界。**完整 20 项原始数据与 SHA-256 指纹见 [`reports/v61_s62_benchmark_summary.json`](reports/v61_s62_benchmark_summary.json)。**

### 1. 代际演进与冻结开发门禁（`61231–61235` + `75121–75125`，`720` 架/臂）

| 模型版本 | 架构与参数 | 冻结护盾 Dev 到达（零改动门禁） | 纯 RL 零护盾 Dev (`admm-k=0`) | 4 案原生 Q 排序 | 256 状态镜像误差 | Checkpoint SHA-256（前 12 位） |
| --- | --- | ---: | ---: | :---: | :---: | :---: |
| `v1.1`（Gate-3 参考） | v1 GraphFormer (3.38M) | `711/720` (`98.75%`, c=8, e=1) | `428/720` (`59.44%`, c=292) | `4/4` | `0.0` | `d8db038b...` |
| `v4.11c@2k` | v4 GraphFormer | `718/720` (`99.72%`, c=2, e=0) | `580/720` (`80.56%`, c=140) | `4/4` | `0.0` | `701103ccdcce` |
| `v5.1a@8k` | v5 GraphFormer (6.04M) | `711/720` (`98.75%`, c=2, e=5) | **`681/720` (`94.58%`, c=36)** | `3/4` | `0.0` | `5614cf2bada3` |
| `v6.1a@6k` | v5 GraphFormer (6.04M) | **`719/720` (`99.86%`, c=0, e=1)** | `651/720` (`90.42%`, c=68) | `3/4` | `0.0` | `1b16099719ec` |
| **`v6.1a@8k`（综合冠军）** | **v5 GraphFormer (6.04M)** | **`718/720` (`99.72%`, c=0, e=1)** | `665/720` (`92.36%`, c=54) | **`4/4`** | **`0.0`** | **`c7c1384c027f`** |
| **`v6.1-Soup-40-60`** | **v5 线性融合 (0.4 v5.1a + 0.6 v6.1a)** | `716/720` (`99.44%`, c=2, e=0, pf=0) | **`680/720` (`94.44%`, c=38)** (`61231: 96.94%`) | **`4/4`** | **`0.0`** | **`89e88b6ce466`** |

### 2. 全量 20-Cell 套件汇总（每模型 6,768 架次，合计 27,072 架次原生 `0.05 s` 评测）

| 评测套件（汇总口径） | `v4.11c@2k` | `v5.1a@8k` | **`v6.1a@8k`** | **`v6.1-Soup-40-60`** |
| --- | ---: | ---: | ---: | ---: |
| **Tier-1 Dev + S6.2 (`720` 架)** | `718/720` (`99.72%`, c=2, cost 17.20) | `711/720` (`98.75%`, c=2, e=5, cost 23.32) | **`718/720` (`99.72%`, c=0, cost 20.61)** | `716/720` (`99.44%`, c=2, pf=0, cost 21.87) |
| **Tier-2 压力集 + S6.2 (`1,380` 架)** | `1334/1380` (`96.67%`, cf 97.39%, c=36) | `1334/1380` (`96.67%`, **cf 98.99%**, c=14) | `1331/1380` (`96.45%`, cf 98.26%, c=24) | **`1335/1380` (`96.74%`, cf 98.41%, c=22)** |
| **Tier-2 压力集纯 RL Raw (`1,380` 架)** | `976/1380` (`70.72%`, c=404, cost 17.47) | `1126/1380` (`81.59%`, u=10, cost 32.18) | **`1138/1380` (`82.46%`, u=2, cost 27.14)** | `1119/1380` (`81.09%`, cost 29.18) |
| **Tier-2B 盲测 OOD + S6.2 (`1,584` 架)** | `1546/1584` (`97.60%`, cf 98.74%, c=20) | `1525/1584` (`96.28%`, **cf 99.37%**, e=38) | **`1546/1584` (`97.60%`, cf 99.12%, c=14, e=19)** | `1539/1584` (`97.16%`, cf 99.24%, c=12) |
| **Tier-2B 盲测 OOD 纯 RL Raw (`1,344` 架)** | `931/1344` (`69.27%`, c=410, cost 20.22) | **`1094/1344` (`81.40%`, cf 83.04%, e=16)** | **`1093/1344` (`81.32%`, e=5, cost 30.43)** | `1082/1344` (`80.51%`, cf 81.92%, cost 33.83) |

### Tier-2B 全新盲测 OOD 汇总（未见种子 `91001–91003`，`1,584` 架）

| 盲测 OOD 子场景（S6.2 护盾） | `v4.11c@2k` | `v5.1a@8k` | **`v6.1a@8k`** | **`v6.1-Soup-40-60`** |
| --- | ---: | ---: | ---: | ---: |
| **36 机超密空域 (`432` 架，1.5× 训练上限)** | `414/432` (`95.83%`, c=12) | `417/432` (`96.53%`, c=4, e=11) | **`422/432` (`97.69%`, cf 99.07%, c=4)** | `419/432` (`96.99%`, cf 99.07%, c=4) |
| **75 km / 200 s 远感知 28 机 (`336` 架)** | `323/336` (`96.13%`, c=4, e=9) | `319/336` (`94.94%`, c=4, e=10) | **`327/336` (`97.32%`, cf 99.40%, c=2)** | `324/336` (`96.43%`, cf 98.81%, c=4) |
| **40% 丢包 + 24 s 低频通信 20 机 (`240` 架)** | **`239/240` (`99.58%`, c=0)** | `230/240` (`95.83%`, c=0, e=6) | **`238/240` (`99.17%`, c=0, e=1)** | `236/240` (`98.33%`, c=2, pf=0) |
| **24 机异构高难 `mixed_full` (`288` 架)** | **`288/288` (`100.0%`, c=0)** | `280/288` (`97.22%`, c=2, e=5) | `281/288` (`97.57%`, c=4, e=3) | **`285/288` (`98.96%`, c=0, pf=0)** |
| **未见重型四发 `0B744` 24 机 (`288` 架)** | **`282/288` (`97.92%`, c=4)** | `279/288` (`96.88%`, **c=0**, e=6) | `278/288` (`96.53%`, c=4, e=5) | `275/288` (`95.49%`, cf 99.31%, c=2) |

### 3. RL 热启动 vs. 冷启动 ADMM 消融（`dev-61231`，`360` 架）

| 模型 | 关闭 RL 热启动 (`--cold-start-admm`) | 启用 RL 热启动（`S6.2` 完整闭环） | 热启动净收益 |
| --- | ---: | ---: | --- |
| `v4.11c@2k` | `355/360` (`98.61%`, c=4, int=585) | **`360/360` (`100.00%`, c=0, int=545)** | **+5 到达 · −4 碰撞 · −40 护盾介入** |
| **`v6.1a@8k`** | `357/360` (`99.17%`, c=2) | **`359/360` (`99.72%`, c=0, e=0, pf=0)** | **+2 到达 · −2 碰撞 · 0 越界** |
| **`v6.1-Soup-40-60`** | `355/360` (`98.61%`, c=2, e=2, int=498) | **`359/360` (`99.72%`, c=0, e=0, pf=0, int=481)** | **+4 到达 · −2 碰撞 · −2 越界** |

---

## 历史闭合基准：v1 / v1.1 论文 Exp 1–6 全矩阵（182/182 SHA-256 审计）

> 以下为 `v1` 终版权重（`checkpoint-0015000.pt`, SHA-256 `d8db038b...`）与 `v1.1` 零通信分布式 MPC 在正式留出 `12001–12005` 及 Exp 1–6 论文全矩阵上的历史完整闭合结果（全部 182/182 证据通过 SHA-256 终审；**自 `v2` 起至 `v6.1`，正式留出 `12001–12005` 始终保持封存未触碰**）：

| 论文实验模块 | 场景与样本量 | 关键实测结论（原生 BlueSky `0.05 s`） |
| --- | --- | --- |
| **原生六场景正式留出 (`12001–12005`)** | 6 族 × 5 种子 = `360` 架 | `v1` 12 s MPC：**`355/360` (`98.61%`, 4 碰撞)**；`v1.1` 18 s 零通信 MPC：**`356/360` (`98.89%`, 0 越界)**；`30 s` 省 **78.9%** 通信达 `353/360` (`98.06%`) |
| **Exp 1 Figure 4 主基准对比** | Case 1/2/3 × 5 种子 = `750` 架 | **Geo-ADMM-RL `750/750` (`100%`, 0 碰撞, 成本 `4.455`)** vs. SARL+KSS `746/750` (4 碰) vs. Hold+KSS `738/750` (12 碰) |
| **Exp 2 未见拓扑零样本外推** | 13 / 15 / 17 航路 (`150` 架/组) | 到达 `61.3% / 59.3% / 56.7%`（较早期基线 `+12 ~ +24 pp`） |
| **Exp 3 机群规模扩展 (`crossing6`)** | 30 / 50 / 80 机 (`150/250/400` 架) | 到达 **`86.7% / 89.6% / 81.0%`**；批决策延迟仅 **`13.4 / 16.7 / 33.2 ms`** |
| **Exp 4 扰动与压力测试** | 30 机对头 / 20 机六航路强风+非合作 | 30 机对头 **`150/150` (0 碰撞)**；20 机强风 `85.0%`、突发插入 `89.5%` |
| **Exp 5 通信鲁棒性（61/61 配置闭合）** | 0%–50% 丢包 × 0–2 步延迟 | **50% 丢包 + 2 步延迟**下热启动达 **`344/360` (`95.56%`)**，较冷启动多救 `15` 架、少 `14` 碰撞 |
| **Exp 6 核心模块消融** | 同预算同种子配对 | 24 步 vs 1 步碰撞降 **60%** (`10→4`)；去潜在跨层边碰撞增 `6×` (`4→28`)；同 Actor 换 KSS 多 `4` 碰且成本 `+22.5%` |

---

## BlueSky 双引擎加速实测

本仓库依赖我们开源的 BlueSky 强化学习加速分支 [**`Reek12138/bluesky-for-rl`**](https://github.com/Reek12138/bluesky-for-rl)：

- **`plan-a-batched-cpu`**（[`406a22f`](https://github.com/Reek12138/bluesky-for-rl/tree/plan-a-batched-cpu)）：多空域 CPU 打包原生 BlueSky 引擎，与单空域原生逐帧 `0.05 s` **经纬度/高度/真空速/航向误差均为 0**，用于 Stage 2 微调与全部正式评测。
- **`plan-b-pytorch-gpu`**（[`f38a7d9`](https://github.com/Reek12138/bluesky-for-rl/tree/plan-b-pytorch-gpu)）：PyTorch 常驻设备张量化空域引擎，单机机动 `0.05 s` 高度误差 `1.27e-11 m`，用于 Stage 1 大规模并行训练。

| 训练配置（单卡 PPU-ZW810E） | 仿真步长 | 吞吐（轮/小时） | 更新速度 (upd/s) | 平均卡利用率 | 峰值显存 |
| --- | :---: | ---: | ---: | ---: | ---: |
| 原生 BlueSky (`9×1` workers) | `0.05 s` | 439 ep/h | 11.78 | 19.2% | 771 MiB |
| **Plan A 重叠采样 + ADMM (`9×8`)** | `0.05 s` | **4,827 ep/h** | **20.95** | **73.2%** | 1,489 MiB |
| **Plan B 512 空域 + ADMM** | `0.25 s` | **26,842 ep/h** | **19.82** | **79.3%** | 1,481 MiB |
| **Plan B 512 空域（等变 + 精确垂向全特性）** | `0.25 s` | **8,886–12,290 ep/h** | **10.44–18.18** | **90.6%** | 2.3–4.0 GiB |

---

## 仓库结构

```text
Geo-ADMM-RL/
├── core/                         # 连续时间冲突几何、图着色、分布式 ADMM 层、精确垂向分层搜索
│   ├── admm_layer.py             # 分布式 ADMM 投影、canonical 8/rho 热启动与延迟乘子传输
│   ├── conflict_graph.py         # 多尺度 (35–75 km) 现有/潜在冲突边构建与 RSTD 禁行区间
│   ├── layer_search.py           # 批处理双机/三机联合分层搜索与安全裕度校验
│   ├── native_vertical.py        # 对齐 BlueSky 0.05s 垂向加速动力学模型
│   └── rstd.py                   # 解析连续时间最近会遇距离与速度可行域
├── models/
│   └── graphformer.py            # v1–v5 Edge-Biased GraphFormer（maneuver_clearance / global+vertical+horizontal context）与等变 Actor/TwinCritic
├── envs/                         # Plan A / Plan B 适配器、观测构建、15 场景与 9 机型机队
│   ├── bluesky_fleet.py          # 9 种真实 ICAO 异构机型性能库与 mixed_curriculum / mixed_full 采样
│   ├── bluesky_traffic.py        # 6 核心 + 9 扩展 + 3 外推场景及 complex/universal_mixture 生成器
│   ├── bluesky_safety.py         # ADMM + 分层搜索 + S5.3/S6.1/S6.2 对称水平逃逸与词典序走廊护盾
│   ├── bluesky_graph.py          # 24D 节点 + 18D 边特征与多感知尺度归一化
│   ├── bluesky_plan_a.py         # 原生 BlueSky CPU 批处理适配器
│   ├── bluesky_plan_b.py         # PyTorch GPU/PPU 向量化异构空域适配器
│   └── ...
├── train/                        # Stage 0 示教/BC、Stage 1 Plan B TD3（v1–v6.1 协同损失）、Stage 2 Plan A 微调
├── eval/                         # 原生 0.05s 配对评测、S6.2 空窗 MPC、多尺度压力矩阵与 Exp 1–6 套件
│   ├── admm_gap_mpc.py           # 零通信分布式 MPC、对称水平逃逸与 S6.2 孤立机零 pf LNAV 恢复
│   ├── multiscale_benchmark.py   # 多尺度 (75/150/250 km)、多机数 (8–36 机)、异构机型与丢包评测器
│   └── ...
├── configs/                      # B737 原生巡航标定参数 (b737_legacy_cruise.json)
├── tests/                        # 123 项几何、安全层、v5 架构、S6.2 护盾、镜像等变与协议回归测试
├── assets/                       # README 内嵌 3D 动态对比 GIF
├── docs/                         # 交互式技术报告 (v6-technical-report.html & index.html)、3D 沙盒与逐帧回放
├── reports/                      # v6.1 + S6.2 20-Cell JSON 基准摘要 (v61_s62_benchmark_summary.json) 与进展日志 (progress.md)
├── AGENTS.md                     # 面向 AI Agent 与研究者的完整复现手册
└── README.md
```

---

## 快速开始

### 1. 准备依赖与 BlueSky 双引擎

```bash
git clone https://github.com/Reek12138/Geo-ADMM-RL.git
cd Geo-ADMM-RL

# 克隆 BlueSky 双引擎加速仓库的两个分支到 third_party/
mkdir -p third_party
git clone -b plan-a-batched-cpu https://github.com/Reek12138/bluesky-for-rl.git third_party/bluesky-plan-a
git clone -b plan-b-pytorch-gpu https://github.com/Reek12138/bluesky-for-rl.git third_party/bluesky-plan-b
```

### 2. 运行全量回归测试（123/123）

```bash
PYTHONPATH=third_party/bluesky-plan-b:. python -B -m pytest tests -q -p no:cacheprovider
```

### 3. 运行原生 `0.05 s` 配对评测（支持 S6.2 护盾与多尺度/异构压力矩阵）

```bash
# 双面板开发评测（启用 S6.2 词典序安全护盾）
PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.bluesky_pair \
  --baseline <baseline_checkpoint.pt> \
  --candidates <v61_checkpoint.pt> \
  --output outputs/native_dev_s62 \
  --device cpu \
  --seed 61231 --seeds 5 --aircraft 12 --control-dt 6.0 --max-steps 400 \
  --admm-k 2 --admm-fallback 0 --component-projection \
  --vertical-heading --directional-heading --dense-extra-rounds 2 \
  --batched-layer-search --early-layer-search --exact-layer-forecast \
  --batched-layer-margin 6.0 --joint-layer-search --joint-layer-reserve 10.0 \
  --admm-communication-period 12.0 --admm-gap-policy mpc \
  --infeasible-heading-escape --gap-mpc-horizontal-progress \
  --ablation --ablate-baseline

# 多尺度 / 多机数 / 异构机型 / 复杂空域评测矩阵
PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.multiscale_benchmark \
  --baseline <baseline_checkpoint.pt> \
  --candidates <v61_checkpoint.pt> \
  --output outputs/multiscale_bench \
  --device cpu --parallel-pairs 6
```

> 完整的 `v6.1` Plan B 训练命令、四级种子隔离纪律、Exp 1–6 论文评估流水线、NVIDIA CUDA vs PPU 设备适配与避坑清单，请查阅 [**`AGENTS.md`**](AGENTS.md)。

---

## 相关仓库与文档

- **BlueSky 加速模拟器**：[`https://github.com/Reek12138/bluesky-for-rl`](https://github.com/Reek12138/bluesky-for-rl)
- **最新 v6.1 + S6.2 交互技术报告**：[`docs/v6-technical-report.html`](docs/v6-technical-report.html)
- **20-Cell 全量实测 JSON 摘要**：[`reports/v61_s62_benchmark_summary.json`](reports/v61_s62_benchmark_summary.json)
- **AI Agent 复现指南**：[`AGENTS.md`](AGENTS.md)
- **完整实验与哈希审计日志**：[`reports/progress.md`](reports/progress.md)
