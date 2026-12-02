# SARL 参数与实现来源

## 训练配置

论文 A.2 的表 3 提供优化及模型超参数。烟测复用作者模型，`train-paper-params` 对齐可以直接配置的值。[论文](https://proceedings.mlr.press/v306/gu26a.html)

| 参数 | `train-source` | `train-paper-params` | 来源 |
| --- | --- | --- | --- |
| Adam、Actor 学习率、折扣 | Adam、1e-4、0.99 | 同源码 | `paper_exact` 且 `source_verified` |
| Replay 容量、隐藏维度、LeakyReLU | 50,000、128、0.2 | 同源码 | `paper_exact` 且 `source_verified` |
| 批大小 | 1024 | 256 | A.2 |
| Critic 学习率 | 1e-3 | 3e-4 | A.2 |
| Target 软更新系数 | 0.01 | 0.005 | A.2 |
| 碰撞和干预惩罚 | -1000、-5 | -50、-10 | A.2 |
| 检测距离上限 | 50 km | 20 km | A.2，仍保留源码的最近 5 个邻居限制 |
| KSS 水平 CPA 阈值 | 5 km | 5 km | `source_verified`，其他几何条件继续使用源码 |
| 仿真步长和控制周期 | 0.05 s、6 s | 同源码 | `source_verified` |
| 更新节奏 | 每个 episode 后，如果 replay 长度大于 batch，则更新 10 次 | 同源码 | `source_verified` |
| Episode 和种子 | CLI 传入 | CLI 传入 | `implementation_assumption`，短跑用于闭环验证 |

## 已知差异

- 当前公开模型包含单头注意力，论文描述 4 头。公开 Critic 读取局部单机观测和动作。论文 CTDE 描述全局状态与联合动作。当前训练保留逐机 Replay、软门控 Actor 优化和固定温度 Gumbel。论文描述直通门控和温度退火。
- 公开 Actor 的 `eval()` 路径依然采样 Gumbel。公开权重文件 `model_A.h5` 是旧 Keras 权重。本实验的首轮推理使用随机初始化。训练后推理回读本次生成的 PyTorch Actor，并使用同一个 20 km 观察配置。
- 公开实现把无噪声路由 logits 的最大项当作探索分支，实际动作来自加噪后的 Gumbel 路由，两者可能不一致。CPU 短训和原始时长上限训练的 seed 0 中，每次训练决策都落在航向轴。源码行为已记录，尚未通过对照实验量化这个路由问题对策略性能的影响。
- 交通生成、动作映射、除表 3 两项惩罚外的奖励公式，以及其余 KSS 条件沿用源码。使用作者仓库中的航路和场景文件，暂无证据证实它们与论文五种子实验的完整生成流程一致。
- 源码在 episode 达到步数上限时将剩余飞机记为 `BOUNDARY`。160 步测试仅覆盖 960 秒仿真时间，记录出的成功率和越界率不适用于与论文表 1/2 比较。
- 训练保存公开格式的 Actor 和 Critic 参数。恢复完整的 optimizer、target、回放与随机数状态需要另外实现。

## 运行时适配

- `source_verified` 的两处启动问题是 `enabled_plugins` 语法错误与 OpenAP 两段未解决的合并冲突。运行副本保留其 HEAD 侧及现有的完整限值矩阵逻辑。
- `implementation_assumption` 将缺失的 `DQN_3D.scn` 复位路径指向所选 Case 的原始 Route SCN，并将运行日志模板和所选航路配对。轨迹、配置与导航缓存写入该次独立输出目录。
- `implementation_assumption` 在实验进程恢复旧 BlueSky 使用的 NumPy 类型别名（`np.bool`/`np.int`/`np.float`），兼容 Python 3.10–3.12 与现代 PyTorch 环境。
- Python 3.12 已移除标准库 `imp`；运行副本的 BlueSky 插件加载器自动替换为等效的 `importlib.util` 文件加载接口。
