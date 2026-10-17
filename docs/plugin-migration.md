# FB-MEBE 插件拆分记录

日期：2026-10-17。

## 已有改进（提交 `6e8b89d`）

- 引入独立 `fb_mebe` 命名空间，避免与上游 `isaaclab_tasks` 包冲突。
- 启动器在 Isaac Sim 启动后注入任务注册；RSL-RL 训练和环境列表使用外部 IsaacLab 的脚本，不写入上游代码。
- 为 FB 训练接入 manager-based 环境，修正观测维度映射和标量日志接口。
- 增加新旧 RSL-RL 配置分支，W&B 改为可选依赖。

这一阶段仍从 `source/isaaclab_tasks` 映射任务源码，agent 也仍放在训练脚本目录中，因此只是过渡状态。

## 本次完成的拆分

1. **独立 agent 包**：`source/fb_agent` 包含 FB/CRL agent、网络、normalizing flow、回放缓存、配置和 checkpoint loader。移除路径注入和闲置的 IsaacLab 序列化依赖，可在普通 PyTorch 环境使用。保留训练数据字段和 checkpoint state-dict 格式；同时修复默认 `clip_grad_norm=None` 导致更新报错的问题。
2. **独立环境插件**：任务实际迁入 `source/fb_mebe/fb_mebe/tasks/fb_quadruped`。公共观测、奖励和随机化配置与机器人配置分开，两个包可以分别打包安装。
3. **Unitree Go1**：新增 Go1 的 FB、Play、RSL、RSL-Play 任务，并设为启动脚本默认机器人。使用外部 IsaacLab 的 Go1 资产和执行器模型；质量/质心随机化与非法接触检查使用 `trunk`。原 Go2 任务保留，使用 `ROBOT=go2` 切换。
4. **外部运行时**：统一通过 `bash/common.sh` 调用 `../IsaacLab/isaaclab.sh -p`。在本机解析为 `/home/rog-b860i-ubuntu/Documents/Project_robotics/IsaacLab`，可用 `ISAACLAB_ROOT` 覆盖；优先使用选定 checkout 的源码，避免旧 editable 安装引用旧路径。
5. **代码库精简**：移除内嵌 IsaacLab 核心、assets、RL、Mimic、上游示例/教程/文档构建/Docker/CI，以及闲置的旧 FB benchmark 和 HumEnv/CPR 代码。保留 FB 训练与回放脚本、原作者声明、许可证，以及本地实验数据。历史实现可从 `6e8b89d` 及更早提交查看。

旧 Direct Go2 task ID 不再注册。历史 checkpoint 的任务配置、机器人和观测语义需要按原实验核对；此次新增 Go1 不代表旧 Go2 权重已完成迁移。

## 验证记录

使用本机外部 IsaacLab checkout（`VERSION=2.3.2`）和现有 `env_isaaclab` Python 环境；其 RSL-RL 为 5.0.1，PyTorch 为 2.7.0+cu128。

- 8 项 CPU 自动测试通过：禁止导入模拟器时的 FB 参数更新、checkpoint 保存/加载与推理一致性、CRL 推理、任务注册、重复注册、外部脚本上下文，以及含空格路径的 shell 参数转发。
- agent 与环境插件分别成功构建 wheel；解包到独立临时目录后，算法导入和 Go1 注册成功，不依赖旧源码目录。
- 外部 IsaacLab 的 `list_envs.py` 成功列出 8 个 Go1/Go2 任务。
- `tests/smoke_isaaclab.py --config-only` 在真实 IsaacLab 中加载全部 8 个环境配置，检查 Go1/Go2 资产和机身选择器；RSL 配置经过当前上游版本适配器。
- Python 语法、shell 语法、Git 空白检查通过。
- **完整仿真训练未验证**：`nvidia-smi` 无法连接驱动，Isaac Sim 报告 `cudaErrorNoDevice`。2 个 CPU 环境的短训尝试已进入 Go1 场景初始化，但 USD 资产服务器访问等待超时，未完成 reset/step 或训练更新。CPU agent 测试不等同于仿真训练通过。

## 后续更新方式

单独更新外部 IsaacLab，并按其要求维护 Isaac Sim、Python、PyTorch 和 RSL-RL 依赖。FB-MEBE 不再需要合并或重打 IsaacLab 源码补丁。

```bash
bash bash/run_python.sh -m unittest discover -s tests -v
bash bash/run_python.sh tests/smoke_isaaclab.py --headless --device cpu --config-only
bash bash/run_python.sh tests/smoke_isaaclab.py --headless --device cuda:0
NUM_ENVS=4 NUM_TRAIN_STEPS=4 bash bash/fb_pretrain.sh \
  agent.compile=false train.eval=false train.save_model=false train.replay_buffer_N=8
```

插件化减少维护范围，但不承诺兼容上游任意破坏性 API 变更。环境适配层仍会受 manager/观测/奖励接口变化影响；RSL 启动器会在上游脚本注册位置变化时明确报错。旧版 RSL-RL 分支保留，本次只验证了本机安装的版本。
