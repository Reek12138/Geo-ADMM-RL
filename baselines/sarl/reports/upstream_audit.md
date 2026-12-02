# SARL 源码审计

源码固定到 `e7bc9f2d02c4e31e4ef63c4dce84e0b5428899eb`，BlueSky 来自作者仓库内嵌的 `0.0.1.dev2`，版本声明位于 `setup.py`。文件清单见 [upstream_tree.txt](upstream_tree.txt)。

| 组件 | 作者仓库位置 | 审计结果 |
| --- | --- | --- |
| BlueSky | `BlueSky.py`，`bluesky/simulation/qtgl/simulation.py` | 支持 detached 模式和定时插件。原始 `data/default.cfg` 的 `enabled_plugins` 赋值只有注释，Python 解析失败。OpenAP 的 `perfoap.py` 含两段 Git 合并标记，交通模块导入失败。 |
| 场景 | `scenario/Route{1,2,3}.scn`，`routes/case_study_init_{1,2,3}.npy` | 分别提供 3、4、6 条航路。SCN 定义显示元素和快进，生成交通的逻辑在插件内。源码默认读取 Case 1 航路，轨迹日志却从 Route3 复制模板，复位还引用仓库中缺失的 `DQN_3D.scn`。 |
| PERG | `plugins/Multi_Agent/Normalizer_GAT.py`，`plugins/Multi_Agent/PhysicsGAT.py` | Ego 20 维，邻居 15 维。单头注意力，固定取 50 km 内最近 5 个目标并填充。所有邻居被 mask 时，源码对整行 `-1e9` 做 softmax，得到均匀权重。 |
| SC-MoE | `plugins/Multi_Agent/PhysicsGAT.py`，`plugins/Multi_Agent/GAT_DDPG.py` | 四种路由意图，动作轴依次为速度、高度、航向。源码推理和目标 Actor 仍采样 Gumbel，温度固定为 1，优化 Actor 时使用软门控。返回的专家 ID 取未加噪的 logits 最大项，可能与实际动作轴不同。 |
| KSS | `plugins/case_step3_SARL.py` 的 `_apply_phase2_shield` | 源码按 CPA、300 ft 高度带、120 s 前视窗口、5 km 水平间距和航空器 ID 实施高度或航向／速度干预。 |
| Actor–Critic | `plugins/Multi_Agent/GAT_DDPG.py`，`plugins/case_step3_SARL.py` | 有独立 Actor、Critic、target 模型、Adam 更新和经验回放。公开实现的 Critic 接收单机局部图及其动作，Replay 存储逐机 raw action，缺少论文 CTDE 所述的全局联合状态和联合动作输入。 |
| 权重 | `model_A.h5` | HDF5 元数据为 TensorFlow 后端、Keras 2.2.4-tf，包含 `policy_out`、`value_out` 和 Dense 参数。作者实现期望 `_actor.pth`、`_critic.pth`，仓库没有跟踪这类权重。GitHub API 的公开 Releases 和 Tags 列表均为空。 |

公开分支已重新核验。 `main` 仍为已固定提交，`test` 的 `0260105780258c78cab2eb0efb9789290cb8314d` 仅跟踪 README。[公开 test 分支](https://github.com/Gu-2002/SARL/tree/0260105780258c78cab2eb0efb9789290cb8314d)

运行时适配器修复工作目录里的配置，显式接入 `case_step3_SARL` 插件，将缺失的复位文件名映射到选定航路的原始 SCN。在独立 BlueSky 副本中保留 OpenAP 两段冲突的空 HEAD 分支，保留上下文中完整的限值矩阵实现。作者 Git checkout 保持干净。

场景和航路文件校验值见 [scenario.sha256](scenario.sha256)。论文和仓库链接见实验目录的 README。
