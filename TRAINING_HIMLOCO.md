# HIMLoco 训练指南 (Unitree G1)

本项目已成功迁移至 **HIMLoco (Hybrid Internal Model)** 算法架构。该架构引入了基于对比学习的状态估计器，能够显著提升机器人在盲走（Blind Locomotion）任务下的鲁棒性。

以下是详细的训练与测试步骤。

## 1. 环境准备

确保你已经安装了 Isaac Gym。由于代码结构发生了变化（新增了 HIM 模块），建议重新安装 `rsl_rl` 以确保所有新模块被正确识别。

打开 PowerShell 终端：

```powershell
# 1. 安装 rsl_rl (包含 HIMPPO, HIMActorCritic 等核心算法)
cd rsl_rl
pip install -e .

# 2. 安装 unitree_rl_gym (包含 G1 机器人环境配置)
cd ..\unitree_rl_gym
pip install -e .
```

## 2. 启动训练

训练脚本位于 `unitree_rl_gym/legged_gym/scripts/train.py`。

```powershell
# 进入脚本目录
cd unitree_rl_gym\legged_gym\scripts

# 启动 G1 机器人的训练
# --task=g1_rough 指定了使用 G1 的环境配置
python train.py --task=g1_rough
```

### 常用参数
*   `--headless`: **推荐**。在不启动图形界面的情况下训练，速度更快，且占用显存更少。
*   `--resume`: 恢复上次中断的训练。
*   `--run_name <name>`: 为本次训练指定一个特定的名称（日志文件夹名）。

**示例：**
```powershell
python train.py --task=g1_rough --headless
```

## 3. 监控训练进度

训练日志和模型权重将保存在 `unitree_rl_gym\logs\g1\` 目录下。

使用 TensorBoard 查看训练曲线：

```powershell
# 在项目根目录下运行
tensorboard --logdir unitree_rl_gym\logs\g1
```

**HIMLoco 特有指标 (关注这些以确保算法正常工作):**
*   **`Loss/estimation`**: 状态估计器的预测误差。**应该随着训练逐渐下降**。
*   **`Loss/swap`**: 对比学习的 Swap Loss。
*   **`Train/mean_reward`**: 机器人的平均奖励，应逐渐上升。

## 4. 可视化/测试策略 (Play)

训练完成后，可以使用 `play.py` 来查看机器人的实际表现。

```powershell
# 进入脚本目录
cd unitree_rl_gym\legged_gym\scripts

# 播放最新的模型
python play.py --task=g1_rough
```

如果需要加载特定的模型，可以在 `play.py` 代码中修改 `load_run` 参数，或者使用 `--load_run` 参数（如果脚本支持）。

## 5. 关键配置说明

如果你需要调整算法参数，请修改 `unitree_rl_gym\legged_gym\envs\g1\g1_config.py`。

### 核心参数 (`G1RoughCfg`)
*   **`env.num_one_step_obs`**: **234**。单帧观测的维度，即 `47` 维本体感知加 `187` 维地形高度采样。
*   **`env.history_len`**: **50**。输入给网络的时间步历史长度。
*   **`env.num_observations`**: 自动计算为 `234 * 50 = 11700`。这是 Actor 网络的实际输入维度。

### 算法参数 (`G1RoughCfgPPO`)
*   **`runner.algorithm_class_name`**: 必须是 `'HIMPPO'`。
*   **`runner.policy_class_name`**: 必须是 `'HIMActorCritic'`。
*   **`runner.runner_class_name`**: 必须是 `'HIMOnPolicyRunner'`。

## 6. 常见问题

*   **报错 `AttributeError: 'HIMActorCritic' object has no attribute 'estimator'`**:
    *   请确保 `rsl_rl` 已重新安装 (`pip install -e .`)，并且 `g1_config.py` 中的 `policy_class_name` 设置正确。
*   **显存不足**:
    *   尝试减小 `num_envs` (在 `g1_config.py` 中，默认可能是 4096，可改为 2048 或 1024)。
    *   使用 `--headless` 模式运行。
