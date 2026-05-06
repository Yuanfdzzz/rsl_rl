import os
import sys

# Ensure local changes are picked up and not overridden by site-packages
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from legged_gym import LEGGED_GYM_ROOT_DIR

import isaacgym
from legged_gym.envs import *
from legged_gym.utils import  get_args, export_policy_as_jit, task_registry, Logger

import numpy as np
import torch


def play(args):
    """
    主推理(播放)函数
    """

    # --- 1. 加载配置 ---
    # 从注册表中获取 'h1' 任务对应的“环境配置(env_cfg)”和“训练配置(train_cfg)”
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)

    # --- 2. 覆盖配置 (关键：使环境适合“推理”而非“训练”) ---
    # 我们不希望在 play 模式下还跑几千个环境，所以限制一下数量
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 100)

    env_cfg.terrain.mesh_type = 'trimesh'  # 使用 trimesh 地形以支持楼梯和斜坡

    # 也只创建小块地形
    env_cfg.terrain.num_rows = 5  # 设置为 5 行
    env_cfg.terrain.num_cols = 5  # 设置为 5 列
    
    # 【重要】关闭所有“训练用”的随机化和课程
    # 关闭课程学习：我们只想看最终效果，不需要从平地开始
    env_cfg.terrain.curriculum = True
    # 关闭噪声：我们想看“完美”传感器下的表现
    env_cfg.noise.add_noise = False
    # 关闭域随机化(Domain Randomization)：使用固定的摩擦力，而不是随机值
    env_cfg.domain_rand.randomize_friction = False
    # 关闭随机推力：不要在测试时推机器人
    env_cfg.domain_rand.push_robots = False
    # (可选) 设置环境为 'test' 模式
    env_cfg.env.test = True

    # --- 3. 创建环境 ---
    # 使用我们“覆盖”过的 env_cfg 来创建推理环境
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    # 获取环境的第一帧观测 (obs)
    obs = env.get_observations()

    # --- 4. 加载策略 (Actor 网络) ---
    # 【重要】告诉 runner 我们要“恢复”或“加载”一个模型
    # 这是 'play' 模式的必需设置
    train_cfg.runner.resume = True
    
    # 再次创建 ppo_runner，但这次它会因为 resume=True 而加载模型
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
    
    # 【核心】从 ppo_runner 中“提取”出纯粹的“推理策略 (policy)”
    # 这个 policy 就是我们训练好的 Actor (演员) 网络
    # 我们在 play 时不再需要 Critic (评论家)
    policy = ppo_runner.get_inference_policy(device=env.device)
    
    # --- 5. (可选) 导出 JIT 模块 ---
    # 将 Actor 网络导出为 TorchScript，方便在 C++ 或其他地方调用
    if EXPORT_POLICY:
        path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'policies')
        export_policy_as_jit(ppo_runner.alg.actor_critic, path)
        print('Exported policy as jit script to: ', path)

    # --- 6. 推理循环 (核心) ---
    # 无限循环，让机器人一直跑
    for i in range(10*int(env.max_episode_length)):
        
        # 1. 演员决策：
        #    把当前的观测(obs)喂给 policy(Actor网络)，得到动作(actions)
        actions = policy(obs.detach())
        
        # 2. 环境执行：
        #    把 Actor 决定的 actions 发给 Isaac Gym 环境 (env.step)
        #    环境返回了“下一步”的观测值 (obs)，以及奖励、是否结束等信息
        obs, _, rews, dones, infos = env.step(actions.detach())

if __name__ == '__main__':
    # 定义一些脚本行为的开关
    EXPORT_POLICY = True
    RECORD_FRAMES = False
    MOVE_CAMERA = False
    
    # 解析命令行参数 (例如 --task, --load_run, --checkpoint)
    args = get_args()
    
    # 调用主播放函数
    play(args)