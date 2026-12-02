# Geo-ADMM-RL

**Structure-Aligned Equivariant Graph Transformer Reinforcement Learning with Distributed Geometric ADMM & Five-Tier Lexicographic Safety Shield for High-Density Heterogeneous 3D Airspace Conflict Resolution**

[![5-Tier 2,106-ac Native 0.05s](https://img.shields.io/badge/5--Tier_(12%E2%86%9280ac)-100.00%25_(2106%2F2106%2C_0_Col)-10b981)](#核心实验结果v100--s85-全-5-档-2106-机实测)
[![Ours-Fast Throughput](https://img.shields.io/badge/Ours--Fast_(v10.0)-%2B18.1%25_Throughput_%C2%B7_%E2%88%9216.1%25_Flight-2563eb)](#2-分档效率对比pure-s85-vs-eco--s85-vs-fast--s85)
[![Ours-Eco Cost](https://img.shields.io/badge/Ours--Eco_(v6.1a)-%E2%88%9236.2%25_Action_Cost_(11.81)-059669)](#1-全-5-档-2106-机12--80-机典型算法对比主表)
[![Comms Robustness](https://img.shields.io/badge/Comms_Loss_60%25_%2F_24s-0_Collisions_%C2%B7_0_Exits-0ea5e9)](#4-核心消融弱网丢包ads-b-噪声与实时算力)
[![Airspace & Fleet](https://img.shields.io/badge/Airspace-21_Topologies_%C2%B7_9_ICAO_Types-8b5cf6)](#测试场景体系21-类拓扑与严格分机型异构动力学9-种-icao)
[![Baselines](https://img.shields.io/badge/Baselines-SARL_(ICML'26)_%C2%B7_VO--3D_%C2%B7_MVP--3D-f59e0b)](#对比算法库与-sarl-icml-2026-复现子项目)
[![BlueSky Accelerator](https://img.shields.io/badge/Simulator-bluesky--for--rl_(Plan_A_%2F_B)-6366f1)](#bluesky-双引擎加速实测)

> **新版交互式技术报告（强烈推荐打开）**：直接浏览器离线打开 [**`docs/v10-technical-report.html`**](docs/v10-technical-report.html)（涵盖 **§0 BlueSky 双引擎加速**、**§1 分布式几何 ADMM 规则**、**§2 Transformer 论文风格等变 GraphFormer RL 结构图**、**§3 12 s 稀疏通信与双轨预测**、**§4 现行 S8.5 五级兜底与解耦**、**§5 完整对比/消融表与指标释义**、**§6 20 场景与分机型动力学**、**§7 全 20 场景 × 9 算法 = 180 条真实 `0.05 s` 物理双画面 60 FPS 交互动图**、**§8 可检索专有名词词典**）。
>
> **AI Agents / 复现手册**：如需一键运行测试、复现 `v10.0` 训练、运行全部 9 种算法 5 档对比基准或操作 SARL 复现子项目，请查阅 [**`AGENTS.md`**](AGENTS.md)。

---

## 目录

- [最新版本亮点（v10.0 + S8.5 双模式协同 · 2026-12）](#最新版本亮点v100--s85-双模式协同--2026-12)
- [交互式技术报告与动态演示](#交互式技术报告与动态演示)
- [核心架构：等变 GraphFormer RL × 分布式几何 ADMM × S8.5 五级兜底](#核心架构等变-graphformer-rl--分布式几何-admm--s85-五级兜底)
- [对比算法库与 SARL (ICML 2026) 复现子项目](#对比算法库与-sarl-icml-2026-复现子项目)
- [核心实验结果（v10.0 + S8.5 全 5 档 2,106 机实测）](#核心实验结果v100--s85-全-5-档-2106-机实测)
- [测试场景体系（21 类拓扑）与严格分机型异构动力学（9 种 ICAO）](#测试场景体系21-类拓扑与严格分机型异构动力学9-种-icao)
- [BlueSky 双引擎加速实测](#bluesky-双引擎加速实测)
- [仓库结构](#仓库结构)
- [快速开始](#快速开始)

---

## 最新版本亮点（v10.0 + S8.5 双模式协同 · 2026-12）

在严格锁定 **原生 BlueSky `dt = 0.05 s` 逐帧物理判定**、**分机型真实 `vs_def`（`5.60–9.00 m/s`）与 `bank_def`（`20°–28°`）动力学**以及 **单卡 RTX 4090 等效算力预算** 的前提下，本仓库已完成 `v1 → v6.1 → v8/v9 → v10.0 + S8.5` 全链路演进，并完成 **Suites 1–5 + v10.0 全 5 档（`12 → 80 ac`、20 个密度×拓扑单元、60 回合、每算法 `2,106` 架次）** 完整实测（结构化数据见 [`reports/v10_paper_benchmark_summary.json`](reports/v10_paper_benchmark_summary.json)）：

1. **同一套冻结 S8.5 兜底安全层上实现“省油 Eco”与“高效 Fast”双帕累托最优，双双达成 `100.00%`（2,106 / 2,106）零碰撞零越界零超时**：
   - **`Ours-Eco (v6.1a + S8.5)`**：`2,106/2,106 (100.00%, 0 撞 / 0 越界 / 0 未完成)`，控制代价 **`11.81`**（较零 RL 纯兜底 `Pure-S8.5` 的 `18.50` 下降 **−36.2%**，全场最低），残余预测失效 PF 从 `298` 降至 **`190`（−36%）**。
   - **`Ours-Fast (v10.0@3k + S8.5)`**：引入严格 Z₂ 镜像偶对称的自由流巡航提速目标（`--cruise-efficiency-weight 0.35 --cruise-target-speed 0.925`）与推进效率奖励（`--efficiency-reward-weight 0.60`），在保持 **`2,106/2,106 (100.00%, 0 撞 / 0 越界 / 0 未完成)`** 的同时，将总有效吞吐推高 **`+18.1%`**（`1.16 → 1.37 架/分`，50 机 **+27.9%**、80 机 **+24.0%**），平均单机飞行时间缩短 **`−16.1%`**（`21.92 → 18.38 min`），全扇区清场时间缩短 **`−15.9%`**（`28.21 → 23.73 min`），残余 PF 降至 **`164`（−45%，36 机瓶颈 −80%：`193 → 39`）**。
2. **RL 与 S8.5 双向正协同（兜底前后对比，同口径 954 机）**：
   - 加装 S8.5 后，`Eco` 与 `Fast` 均从裸跑 `90.7%–92.4%` 跃升至 **`100.00% (0/0/0)`**，且因提前化解连锁冲突，控制代价反向骤降 **−44% 至 −53%**；
   - 极端断盾情况下，纯 RL 裸跑仍守住 **`90.7%–92.4%`**（远优于纯兜底脱盾跌回的 **`39.5%`**）。
3. **大幅领先经典几何法与最新 MARL 基线（2,106 机全 5 档）**：
   - 对比 `Uncontrolled` (`37.08%`)、`MVP-3D` (`58.59%`)、`SARL-Press + KSS (ICML'26)` (`59.40%`)、`VO-3D / ORCA-3D` (`84.62%`)、`Vanilla TD3 + S8.5` (`99.76%, 2 撞`) 与 `Pure-S8.5` (`99.76%, 1 越界 / 4 超时`)，`Ours-Eco` 与 `Ours-Fast` 是唯二实现 **100.00% 到达、0 碰撞、0 越界、0 超时** 的方法。
4. **弱网丢包、ADS-B 噪声与 80 机实时算力全面闭环**：
   - **60% 丢包 + 24 s 低频通信**：`0 碰撞、0 越界`（`99.46%` 到达），80 机单机带宽仅 **`0.202 KB/s`**；
   - **民航真实 ADS-B 观测噪声**（`100 m / 1.5 m/s / 25 ft`）：真值 `0.05 s` 审计达 **`99.27%`**（`99.58%` 零碰撞，`0` 越界）；
   - **实时推理耗时**：单卡 RTX 4090 GPU 上 80 机全步仅 **`80.7 ms`**（`1.01 ms/机`，占 `6,000 ms` 控制周期 `1.35%`），单核 CPU 仅 `970.3 ms`。
5. **完整内置对比算法库与 SARL (ICML 2026) 复现子项目**：
   - `baselines/sarl/` 完整收录经过代码级审计的 ICML 2026 SARL 复现代码、10 个消融补丁与单元测试；
   - `baselines/classical_3d.py`、`baselines/sarl_evaluator.py` 与 `eval/paper_benchmark.py` 提供所有 9 种算法统一评测与 180 条轨迹录制流水线。
   - **严格防 Hack 纪律**：正式 Holdout（`12001–12005`）在整个 `v2–v10` 迭代期间保持 **100% 封存未触碰**。

---

## 交互式技术报告与动态演示

### 1. 六航路交叉 & 近对头三维冲突解脱示意

![Six-Route 12-Aircraft 3D Conflict Resolution Comparison](assets/crossing6_3d_comparison.gif)

![Head-On 3D Vertical Layer Split Comparison](assets/headon_3d_comparison.gif)

### 2. 离线交互式 HTML 技术报告（`docs/`）

| 页面 | 内容说明 |
| --- | --- |
| [**`docs/v10-technical-report.html`**](docs/v10-technical-report.html) | **🆕 v10.0 + S8.5 终版完整交互技术报告（`§0–§8`）**：内置 BlueSky 双引擎加速对比、ADMM/GraphFormer/通信/S8.5 论文级矢量图、全指标定义卡与可检索专有名词词典，以及 **全 20 场景 × 9 算法 = 180 条真实 `0.05 s` 物理双画面 60 FPS 交互动图** |
| [**`docs/v9-technical-report.html`**](docs/v9-technical-report.html) | `v9.0 + S8.5` 轴解耦上游疏解与 17 场景评测报告 |
| [**`docs/eval-animations.html`**](docs/eval-animations.html) | 17 场景原生 `0.05 s` 动画回放集 |
| [**`docs/v6-technical-report.html`**](docs/v6-technical-report.html) | `v6.1 + S6.2` 零基础交互式报告与 20-Cell 看板 |
| [**`docs/index.html`**](docs/index.html) | `v1.1` 研究生级数学推导（RSTD / 分布式 ADMM / 零通信 MPC）与 Exp 1–6 论文闭合报告 |
| [**`docs/interactive-3d-demo.html`**](docs/interactive-3d-demo.html) | 交互式 3D 空域可视化沙盒（鼠标旋转视角、切换 ADMM 轮数） |

---

## 核心架构：等变 GraphFormer RL × 分布式几何 ADMM × S8.5 五级兜底

```mermaid
flowchart LR
    A["BlueSky Airspace<br/>Plan B GPU (2,915x Train)<br/>Native 0.05s (Eval)<br/>21 Topologies · 9 ICAO Types"] --> B["Dynamic Conflict Graph<br/>24D Node + 18D Edge<br/>+ V/H/Maneuver Context"]
    B --> C["Exact Z2-Equivariant GraphFormer<br/>6.04M Actor · 4 Layers · Width 256<br/>Edge-Biased + Spatial Global MHA"]
    C --> D["Sparse 4-Way SC-MoE Proposal<br/>HOLD / SPD / ALT / HDG<br/>Eco (v6.1a) or Fast (v10.0)"]
    C --> E["Even-Symmetric ADMM Warm-Start<br/>dual d^(0), penalty rho, mobility w"]
    D --> F["S8.5 5-Tier Decoupled Shield<br/>T1: K=2(+4) Component ADMM<br/>T2: Exact 0.05s 4-Stack / Joint3 Layer<br/>T3: Infeasible Heading Escape<br/>T4: Last-28s 3D TCAS-RA Escape<br/>T5: Z2 Corridor Wall Shield"]
    E --> F
    F --> G["Safe 3D Commands<br/>Even Step: 12s V2V ADMM<br/>Odd Step: Zero-Comm Gap-MPC"]
    G --> A
    B -.-> H["Twin GraphFormer Critics (6.89M)<br/>24-Step Return + Calibrated Collision Head<br/>Mirror-Even Efficiency & Decoupled Loss"]
    F -.-> H
```

### 核心设计三大解耦与 v10.0 效率协同机制

1. **严格 Z₂ 镜像等变 GraphFormer（`models/graphformer.py`）**：
   - `6.04M` Actor / `6.89M` TwinCritic，包含 4 层边偏置局部 + 全局空间双注意力、三路物理先验上下文（29D 垂直五层 / 24D 水平与速度 / 24D 七角度机动 CPA）与零初始化策略精修残差。
   - 前向并行运行原图 $G$ 与镜像图 $\mathcal{M}(G)$ 并按奇偶对称聚合，256 个原生冻结状态实测 **最大镜像误差严格 `0.0`**（消融显示关闭镜像等变会使控制代价暴涨 `5.9×`）。
2. **三大解耦原则 + S8.5 五级级联兜底（`envs/bluesky_safety.py`, `eval/admm_gap_mpc.py`）**：
   - **轴解耦**：上游疏解（`--upstream-speed-alt-only`）与 `v10.0` 巡航提速严格锁定速度/高度轴，截断航向轴梯度，根治走廊蛇形震荡；
   - **空间解耦**：按冲突图连通分量（`by_component`）独立并行求解，安全飞机直接放行；
   - **职责解耦**：偶数步（12 s 周期）走五级级联兜底（Tier 1 热启动 ADMM → Tier 2 离散 4-Stack/三机联合层搜索 → Tier 3 不可行航向逃逸 → Tier 4 最后 28 s 3D 紧急逃逸 → Tier 5 镜像等变走廊护墙）；奇数步零通信走双轨悲观 `Gap-MPC`（Nominal + Sense）。
3. **v10.0 镜像偶对称自由流效率协同（`train/td3.py`, `train/bluesky_td3.py`, `scripts/train_v10.sh`）**：
   - 通过 `_cruise_clear_masks` 精确识别三维无冲突自由流飞机，施加镜像偶对称巡航提速损失（`--cruise-efficiency-weight 0.35 --cruise-target-speed 0.925`）与推进效率塑形奖励（`--efficiency-reward-weight 0.60`），并在导航/锚定正则中豁免自由流加速飞机的 `HOLD` 拉回（`exclude_hold` / `exclude_mask`）；一旦进入潜在冲突区，效率项立即清零，100% 让位给零碰撞安全。

---

## 对比算法库与 SARL (ICML 2026) 复现子项目

本仓库在 [`baselines/`](baselines/) 目录下完整提供所有论文对比基线的可复现代码：

| 路径 | 定位与内容 |
| --- | --- |
| [**`baselines/sarl/`**](baselines/sarl/README.md) | **SARL (ICML 2026, Gu et al.) 完整审计与复现子项目**：修复上游仓库 4 类缺陷，在原生 `0.05 s` BlueSky 上实现 Case 1 `99.87%` / Case 2 `100.0%` / Case 3 `99.07%`（全面达到并超越论文 Table 1），含 `scripts/`、`variants/`（10 个消融补丁）、`tests/test_paper_models.py` 与 `reports/` 审计报告 |
| [`baselines/classical_3d.py`](baselines/classical_3d.py) | 经典非学习三维避碰基线：`Uncontrolled`（无控下界）、`MVP-3D`（BlueSky 经典三维势场法）、`VO-3D`（三维互惠速度障碍 / ORCA-3D） |
| [`baselines/sarl_evaluator.py`](baselines/sarl_evaluator.py) | ICML 2026 SARL `SparseActor`（20D ego / 15D neighbor / 4-head PERG / SC-MoE）、实时观测构造器与官方 `KSS` + LNAV 回接护盾桥接器 |
| [`eval/paper_benchmark.py`](eval/paper_benchmark.py) | 统一 5 档 20 单元（`12 → 80 ac`, 2,106 架）原生 `0.05 s` 基准评测器，持久化多进程 BlueSky 池支持全部 9 种算法、护盾消融、通信丢包与 ADS-B 观测噪声 |
| [`eval/record_demo_trajectories.py`](eval/record_demo_trajectories.py) | 20 场景 × 9 算法（180 条真实 `0.05 s` 物理轨迹）交互式报告录制器 |

---

## 核心实验结果（v10.0 + S8.5 全 5 档 2,106 机实测）

> **统一原生判定口径**：原生 BlueSky `bs.sim.step()`（`fast=False`, `dt = 0.05 s` 逐帧扫描）、控制周期 `6.0 s`、严格分机型 `vs_def` (`5.60–9.00 m/s`) & `bank_def` (`20°–28°`)；水平 `< 5 km` 且垂直 `< 300 ft (91.44 m)` 判碰撞；横向偏航 `> 20 km` 判越界；控制代价权重 `(速度, 高度, 航向) = (1, 2, 4)`。完整机器可读结果见 [`reports/v10_paper_benchmark_summary.json`](reports/v10_paper_benchmark_summary.json)。

### 1. 全 5 档 2,106 机（12 → 80 机）典型算法对比主表

| 典型算法（2,106 架次 · 5 密度 × 20 单元 × 3 种子） | 到达率 | 碰撞 | 越界 | 未完成 | 残余 PF | 控制代价 | 清场时间 | 单机飞行 | 有效吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Uncontrolled`（无控直飞下界） | 37.08% | 1,055 | 256 | 14 | — | 0.00 | 27.20m | — | — |
| `SARL-5k Raw`（ICML'26 无护盾） | 44.35% | 1,078 | 91 | 3 | — | 38.84 | — | — | — |
| `MVP-3D`（BlueSky 经典 3D 势场法） | 58.59% | 872 | 0 | 0 | — | 25.09 | 27.24m | — | — |
| `SARL-5k + KSS`（ICML'26 标准版） | 58.88% | 630 | 232 | 4 | — | 102.26 | — | — | — |
| `SARL-Press + KSS`（ICML'26 最强压力版） | 59.40% | 834 | 15 | 6 | — | 141.59 | 28.89m | — | — |
| `Vanilla TD3 Raw`（10万步非等变裸跑） | 70.51% | 620 | 1 | 0 | — | 15.11 | — | — | — |
| `VO-3D`（ORCA-3D 速度障碍法） | 84.62% | 307 | 11 | 6 | — | 26.89 | 28.50m | — | — |
| `Geo-ADMM-RL v8.0 Raw`（纯 RL 无护盾） | 90.27% | 195 | 4 | 6 | — | 38.50 | — | — | — |
| `Vanilla TD3 + S8.5`（10万步非等变 + 同护盾） | 99.76% | 2 | 0 | 3 | 240 | 19.12 | 27.63m | — | — |
| `Pure-S8.5`（零 RL 纯兜底基线） | 99.76% | 0 | 1 | 4 | 298 | 18.50 | 28.21m | 21.92m | 1.16/m |
| **`Ours-Eco (v6.1a + S8.5)`（省油版）** | **100.00%** | **0** | **0** | **0** | 190 (−36%) | **11.81 (−36.2%)** | 27.42m | 21.66m | 1.19/m |
| **`Ours-Fast (v10.0@3k + S8.5)`（高效版）** | **100.00%** | **0** | **0** | **0** | **164 (−45%)** | 27.89 | **23.73m (−15.9%)** | **18.38m (−16.1%)** | **1.37/m (+18.1%)** |

### 2. 分档效率对比（`Pure-S8.5` vs `Eco + S8.5` vs `Fast + S8.5`）

| 评测档位（架次） | `Pure-S8.5` 飞行 / 清场 / 吞吐 | `Eco + S8.5` 飞行 / 清场 / 代价 | `Fast + S8.5` 飞行 / 清场 / 吞吐 | `Fast` 相对 `Pure-S8.5` 收益 |
| --- | ---: | ---: | ---: | --- |
| `dev_12ac` (216 机) | 19.00m / 22.22m / 0.54 | 18.86m / 22.07m / 11.06 | **16.42m / 19.48m / 0.62** | 飞行 **−13.6%** · 吞吐 **+14.8%** |
| `ood_24ac_b744` (288 机 · 盲测) | 16.25m / 21.07m / 1.14 | 16.18m / 21.01m / 11.04 | **15.21m / 20.09m / 1.20** | 飞行 **−6.4%** · 吞吐 **+5.3%** |
| `ood_36ac` (432 机 · 最高密瓶颈) | 17.84m / 27.85m / 1.33 | 17.63m / 25.32m / 15.37 | **15.14m / 22.68m / 1.59** | 清场 **−5.17m** · 吞吐 **+19.5%** · PF **−80%** (`193→39`) |
| `rand_50ac_mixed` (450 机 · 混杂) | 25.11m / 39.02m / 1.29 | 24.76m / 38.59m / 8.41 | **20.52m / 30.39m / 1.65** | 清场 **−8.63m** · 吞吐 **+27.9%** |
| `rand_80ac_mixed` (720 机 · 极密) | 25.52m / 39.39m / 2.04 | 25.17m / 38.26m / 12.34 | **20.82m / 31.83m / 2.53** | 清场 **−7.56m** · 吞吐 **+24.0%** |

### 3. 现行 S8.5 兜底前后效果对比（同口径 954 机：`dev_12ac` + `ood_24ac_b744` + `rand_50ac_mixed`）

| 策略组 | 兜底开关 | 到达率 (954 机) | 碰撞 | 越界 | 未完成 | 控制代价 | 清场时间 | 单机飞行 | 有效吞吐 | 平均 CAS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **纯兜底（无 RL）** | 兜底前 (`Uncontrolled`) | 39.52% (377) | 423 | 146 | 8 | 0.00 | 23.86m | — | 0.35/m | — |
| | 兜底后 (`Pure-S8.5`) | 99.79% (952) | 0 | 0 | 2 | 13.69 | 25.74m | 21.05m | 0.90/m | 251.5 kt |
| **Eco 省油版 (`v6.1a`)** | 兜底前 (`Eco Raw`) | 92.35% (881) | 70 | 0 | 3 | 17.37 | 26.53m | — | 0.81/m | — |
| | **兜底后 (`Eco + S8.5`)** | **100.00% (954)** | **0** | **0** | **0** | **9.80 (−44%)** | 25.56m | 20.84m | 0.91/m | 252.9 kt |
| **Fast 高效版 (`v10.0`)** | 兜底前 (`Fast Raw`) | 90.67% (865) | 86 | 1 | 2 | 50.65 | 22.52m | 16.87m | 0.93/m | 293.8 kt |
| | **兜底后 (`Fast + S8.5`)** | **100.00% (954)** | **0** | **0** | **0** | **24.08 (−53%)** | **22.18m (−14%)** | **17.99m (−15%)** | **1.04/m (+16%)** | **291.4 kt** |

### 4. 核心消融、弱网丢包、ADS-B 噪声与实时算力

- **Suite 2 护盾与热启动消融（1,170 机）**：`Raw 92.65% (80 col)` → `Frozen/S6.2 98.29% (4 col, 4 ex, 12 un)` → `S8 关走廊护墙 98.63% (0 col, 5 ex)` → `ColdStart-S8.5 99.57% (2 col)` → **`Full-S8.5 99.40% (0 col)`**。
- **Suite 3 策略机制消融（纯 RL 裸跑 954 机）**：`v6.1a 92.35% (70 col, cost 19.51)` → `v7.0 全轴耦合上游 90.04% (90 col, cost 31.98)` → `v8.0 关镜像等变 92.56% (64 col, cost 198.24)` → **`v8.0 解耦+镜像 95.07% (42 col, cost 33.46)`** → **`v9.0-Soup 95.49% (40 col, 0 ex, cost 28.02)`**。
- **Suite 4A 弱网丢包（738 机）**：`0%/12s (99.46%)` → `20%/12s (99.73%)` → `40%/24s (99.59%)` → **`60% 丢包 / 24s (99.46%)`**，全程 **0 碰撞、0 越界**。
- **Suite 4B ADS-B 观测噪声（954 机，真值 `0.05 s` 审计）**：Clean `99.58% (0 col)` → 真实民航噪声 `100 m / 1.5 m/s / 25 ft` 仍达 **`99.27% (99.58% 零碰撞, 0 越界)`** → 极端 `250 m / 3 m/s / 50 ft` 平滑降至 `94.55% (0 越界)`。
- **Suite 4C 实时延迟与通信带宽（N = 12 → 80 机）**：单卡 RTX 4090 GPU 全步 **`42.7 → 80.7 ms`**（`3.56 → 1.01 ms/机`）；单核 CPU **`34.9 → 970.3 ms`**；单机 V2V 带宽 **`0.053 → 0.202 KB/s`**。

---

## 测试场景体系（21 类拓扑）与严格分机型异构动力学（9 种 ICAO）

- **主评测 5 档 20 单元矩阵（`eval/paper_benchmark.py`）**：
  1. `dev_12ac`（12 机 · 300 km · B737）：`crossing3`, `crossing4`, `crossing6`, `head_on`, `yaw_plus15`, `yaw_minus15`（6 单元）
  2. `ood_24ac_b744`（24 机 · 300 km · **100% 盲测重型 `0B744`**）：`crossing6`, `merge_funnel`, `multi_hotspot`, `complex_airspace`（4 单元）
  3. `ood_36ac`（36 机 · 300 km · B737 密集饱和）：同上 4 类（4 单元）
  4. `rand_50ac_mixed`（50 机 · 400 km · 四机型混杂）：`random_free_flight`, `asymmetric_multi_hub`, `terminal_mixed_flow`（3 单元）
  5. `rand_80ac_mixed`（80 机 · 400 km · 四机型极密盲测）：同上 3 类（3 单元）
- **代码库全量 21 种拓扑家族（`envs/bluesky_traffic.py`）**：除上述 12 种外，另含 `crossing8`、`corridor_overtake`、`ring_cw`、`ring_ccw`、`bottleneck_alt2`、`gust_yaw_mixed` 及 3 类超密外推拓扑 `crossing13 / 15 / 17`。
- **9 种真实 ICAO 异构机型（`envs/bluesky_fleet.py`）**：严格按机型将真实爬升率 `vs_def`（`DH8D 5.60 m/s`、`0B744 5.85 m/s`、`B737 7.62 m/s`、`E190 8.50 m/s`、`C550 9.00 m/s`）与滚转角 `bank_def`（`0B744 20°` 至 `C550 28°`）贯通至原生 BlueSky 自动驾驶仪与 S8.5 连续时间垂直预测器。

---

## BlueSky 双引擎加速实测

本仓库依赖我们开源的 BlueSky 强化学习加速分支 [**`Reek12138/bluesky-for-rl`**](https://github.com/Reek12138/bluesky-for-rl)，实现“Plan B 高通量张量训练 + Plan A 原生 `0.05 s` 零误差评测”的训测分离闭环：

| 引擎配置（单卡 RTX 4090 基准） | 纯仿真微基准 (`ac·步/s`) | 端到端训练吞吐 | GPU 利用率 | 600 帧 B737 三维对齐误差 | 定位 |
| --- | ---: | ---: | ---: | ---: | --- |
| 原生 BlueSky（单环境 / 9×1 进程） | 263.8 (`1.0×`) | ~47 / 439 ep/h | 19.2% | 官方基准真值 | 单场景验证 |
| **Plan A**（CPU 无损 32 空域 / 9×8 重叠） | **5,266.3 (`20.0×`)** | **4,827 ep/h (`11.0×`)** | **73.2%** | 经纬/高/速/航向 **严格 `0.0`** | 正式 `0.05 s` 评测 & 高保真微调 |
| **Plan B**（GPU 512–1,024 空域全显存） | **768,870.9 (`~2,915×`)** | **26,842 ep/h (`61.1×`)** | **79.3%–90.6%** | 高 `1.40e-10 m` · 航 `2.84e-14°` | 大规模异构 MARL 预训练（显存 ≤3.4 GiB） |

> 开启全特性等变 + 精确垂向 ADMM 训练时，Plan B 仍维持 `8,886–12,290 ep/h`（单轮 `v10.0` 4,500 次更新仅需 ~32 分钟）；评测侧通过持久化多进程 BlueSky 池（`bs.init` 一次 + `bs.sim.reset()` 复用）彻底消除冷启动开销。

---

## 仓库结构

```text
Geo-ADMM-RL/
├── core/                            # 连续时间 CPA/RSTD、多尺度冲突图、分布式 ADMM 层、0.05s 垂向模型与联合分层搜索
├── models/
│   └── graphformer.py               # v1–v5 严格 Z2 镜像等变 GraphFormer Actor (6.04M) & TwinCritic (6.89M)
├── envs/                            # Plan A/B 适配器、21 类拓扑、9 种 ICAO 异构机队与 S8.5 五级级联安全层
├── train/                           # Stage 0 BC、Plan B TD3（含 v10.0 镜像偶对称效率协同）、Stage 2 原生微调
├── baselines/                       # 对比算法库
│   ├── classical_3d.py              # Uncontrolled、BlueSky MVP-3D 势场法、VO-3D (ORCA-3D) 速度障碍法
│   ├── sarl_evaluator.py            # ICML'26 SARL SparseActor + PERG 观测 + 官方 KSS 与 LNAV 回接护盾
│   └── sarl/                        # ICML'26 SARL 完整复现子项目（scripts/、variants/、tests/、reports/、README.md）
├── eval/                            # 原生 0.05s 评测套件
│   ├── paper_benchmark.py           # 统一 5 档 20 单元（12→80 ac, 2,106 架）Suites 1–5 + v10.0 效率评测器
│   ├── record_demo_trajectories.py  # 20 场景 × 9 算法（180 条真实轨迹）交互报告录制器
│   ├── admm_gap_mpc.py              # 12–24 s 零通信双轨 Gap-MPC、最后 28 s 3D 逃逸与走廊护墙
│   ├── bluesky_pair.py              # 配对原生 0.05 s 评测器
│   └── multiscale_benchmark.py      # 多尺度（75/150/250 km）/ 多机数 / 通信降频矩阵
├── scripts/
│   └── train_v10.sh                 # 一键复现 v10.0 Fast 效率协同训练脚本（单卡 GPU）
├── configs/                         # B737 原生巡航标定参数
├── tests/                           # 136 项几何、S8.5 护盾、镜像等变、v10.0 效率协同与基线单元测试
├── docs/                            # 交互式技术报告（v10-technical-report.html 等）与 3D 沙盒
├── reports/                         # v10_paper_benchmark_summary.json、v61_s62_benchmark_summary.json 与 progress.md
├── AGENTS.md                        # 面向 AI Agent 与研究者的完整工程与复现手册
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

### 2. 运行全量单元测试（136/136 通过）

```bash
PYTHONPATH=third_party/bluesky-plan-b:. \
  python -B -m pytest tests -q -p no:cacheprovider
```

（若已按 [`baselines/sarl/README.md`](baselines/sarl/README.md) 克隆上游 `Gu-2002/SARL` 到 `baselines/sarl/third_party/SARL`，可再执行 `PYTHONPATH=baselines/sarl/third_party/SARL:. python -B -m pytest baselines/sarl/tests -q -p no:cacheprovider` 验证 SARL 独立子项目测试。）

### 3. 运行统一 5 档 2,106 机基准与所有对比算法（原生 `0.05 s`）

```bash
# 运行经典几何基线（uncontrolled / mvp_3d / vo_3d）
PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.paper_benchmark \
  --method vo_3d --shield none --workers 8 --device cpu --output outputs/bench_vo3d.json

# 运行 ICML'26 SARL + KSS 对比基线
PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.paper_benchmark \
  --method sarl --shield kss --checkpoint <sarl_actor.pth> \
  --workers 8 --device cuda --output outputs/bench_sarl_kss.json

# 运行 Geo-ADMM-RL（Eco v6.1a 或 Fast v10.0）+ S8.5（改 --shield none 即脱盾裸跑）
PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.paper_benchmark \
  --method rl --shield s85 --checkpoint <v10_checkpoint_0003000.pt> \
  --workers 8 --device cuda --output outputs/bench_fast_s85.json

# 运行纯兜底基线 Pure-S8.5
PYTHONPATH=third_party/bluesky-plan-a:. python -B -m eval.paper_benchmark \
  --method pure_s85 --shield s85 --workers 8 --device cuda --output outputs/bench_pure_s85.json
```

### 4. 复现 v10.0 Fast 效率协同训练（单卡 GPU，~32 分钟）

```bash
INIT_CKPT=<v61a_checkpoint_0008000.pt> OUT_DIR=outputs/v10_eff_run DEVICE=cuda \
  bash scripts/train_v10.sh
```

> 更多训练超参、四级种子隔离纪律、Exp 1–6 论文流水线与 SARL 子项目复现细节，请参阅 [**`AGENTS.md`**](AGENTS.md) 与 [**`baselines/sarl/README.md`**](baselines/sarl/README.md)。

---

## 相关仓库与文档

- **BlueSky 加速模拟器**：[`https://github.com/Reek12138/bluesky-for-rl`](https://github.com/Reek12138/bluesky-for-rl)
- **最新 v10.0 + S8.5 全 20 场景 × 9 算法交互技术报告**：[`docs/v10-technical-report.html`](docs/v10-technical-report.html)
- **Suites 1–5 + v10.0 结构化基准数据**：[`reports/v10_paper_benchmark_summary.json`](reports/v10_paper_benchmark_summary.json)
- **SARL (ICML 2026) 复现子项目**：[`baselines/sarl/README.md`](baselines/sarl/README.md)
- **AI Agent 工程与复现手册**：[`AGENTS.md`](AGENTS.md)
