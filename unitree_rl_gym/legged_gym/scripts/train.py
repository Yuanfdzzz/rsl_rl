import os
import numpy as np
from datetime import datetime
import sys
# Add the root directory to sys.path to ensure local changes are picked up
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import isaacgym
from legged_gym.envs import *
# 导入 get_args (用于解析命令行参数) 和 task_registry (用于创建环境和算法)
from legged_gym.utils import get_args, task_registry
import torch

def train(args):
    """
    主训练函数
    """
    
    # --- 1. 创建环境 ---
    # task_registry (任务注册表) 是一个“工厂”
    # 它根据你传入的 --task="**" 参数，查找并创建对应的环境 'env'
    # env_cfg 是这个环境的配置
    env, env_cfg = task_registry.make_env(name=args.task, args=args)

    # --- 2. 创建算法执行器 (PPO Runner) ---
    # task_registry 再次登场，这次它创建 PPO 算法的“执行器” (ppo_runner)
    # 
    # 【关键点】: 注意 `env=env` 这个参数！
    # 这就是“组装”的那一步：我们把“环境”env 传递给了“算法大脑”ppo_runner。
    # 这样 ppo_runner 就能控制 env 去执行 step() 了。
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args)

    # --- 3. 开始训练 ---
    # 这是唯一一行启动训练的代码。
    # 所有复杂的强化学习循环 (收集数据、计算奖励、更新 Actor-Critic) 
    # 都封装在 rsl_rl 库的 .learn() 方法中了。
    # 它会一直运行，直到达到 train_cfg 中设置的最大迭代次数 (max_iterations)。
    ppo_runner.learn(num_learning_iterations=train_cfg.runner.max_iterations, init_at_random_ep_len=True)

if __name__ == '__main__':
    # 解析命令行参数 (例如 --task, --headless, --num_envs 等)
    args = get_args()
    
    # 调用主训练函数
    train(args)