"""
正式評估：在一組固定的起始狀態上，比較不同策略的表現。

評估時：
  - 每個策略都用「同一組 seed」，起點完全一樣，數字才能互相比較
  - Q-table 策略只選 argmax：不探索、不更新

用法：
  python evaluation.py                          # 評估 q_table/ 裡最新的 Q-table
  python evaluation.py a.npy b.npy c.npy        # 評估多個 Q-table（例如不同訓練 seed），會另外算平均
  python evaluation.py --episodes 200 --seed-start 1000
"""
import argparse
import csv
import glob
import math
import os
from datetime import datetime

import gymnasium as gym
import numpy as np

ENV_ID = "MountainCar-v0"
GOAL_VELOCITY = 0.05
Q_DIR = "/home/lin/Machine_Learning/final/q_table"
RESULT_DIR = "/home/lin/Machine_Learning/final/results"


def make_env():
    return gym.make(ENV_ID, goal_velocity=GOAL_VELOCITY)


# =====================================================================
# 離散化（必須跟 q-learning.py 的 getindex 一模一樣，不然查表會查錯格）
# =====================================================================
def getindex(velocity, position, low, high, m, n):
    velocity_index = math.floor((velocity - low[1]) / ((high[1] - low[1]) / m))
    position_index = math.floor((position - low[0]) / ((high[0] - low[0]) / n))
    return min(velocity_index, m - 1), min(position_index, n - 1)


# =====================================================================
# 策略：輸入 observation，回傳 action
# =====================================================================
def make_q_policy(q_table, low, high):
    m, n, _ = q_table.shape

    def policy(observation):
        v_idx, p_idx = getindex(observation[1], observation[0], low, high, m, n)
        return int(np.argmax(q_table[v_idx][p_idx]))    # 不探索、不更新
    return policy


def rule_policy(observation):
    return 0 if observation[1] <= 0 else 2               # 第 0 步的規則：往哪動就往哪推


def make_random_policy(seed=0):
    rng = np.random.default_rng(seed)                    # 固定 seed，隨機策略的結果也能重現

    def policy(observation):
        return int(rng.integers(0, 3))
    return policy


# =====================================================================
# 評估
# =====================================================================
def run_episode(env, policy, seed):
    """跑一回合，回傳 (步數, 是否成功, 累積 reward, 軌跡)"""
    observation, info = env.reset(seed=seed)
    positions, velocities = [observation[0]], [observation[1]]
    total_reward, steps = 0.0, 0
    while True:
        observation, reward, terminated, truncation, _ = env.step(policy(observation))
        total_reward += reward
        steps += 1
        positions.append(observation[0])
        velocities.append(observation[1])
        if terminated or truncation:
            return steps, bool(terminated), total_reward, (positions, velocities)


def evaluate(policy, seeds, env=None):
    """在每個 seed 上跑一回合，回傳每回合的結果"""
    own_env = env is None
    env = env or make_env()
    steps, success, rewards = [], [], []
    for seed in seeds:
        s, ok, r, _ = run_episode(env, policy, seed)
        steps.append(s)
        success.append(ok)
        rewards.append(r)
    if own_env:
        env.close()
    return {"seed": np.array(seeds), "steps": np.array(steps),
            "success": np.array(success), "reward": np.array(rewards)}


def summarize(result):
    steps, success = result["steps"], result["success"]
    return {
        "success_rate": success.mean(),
        "avg_steps": steps.mean(),                                       # 失敗的回合算 200 步
        "avg_steps_success": steps[success].mean() if success.any() else float("nan"),
        "worst_steps": steps.max(),
        "std_steps": steps.std(),
    }


# =====================================================================
# 主程式
# =====================================================================
def newest_q_table():
    candidates = [f for f in glob.glob(os.path.join(Q_DIR, "*.npy"))
                  if not f.endswith(("_rewards.npy", "_visits.npy"))]
    if not candidates:
        raise FileNotFoundError(f"{Q_DIR} 裡找不到 Q-table")
    return max(candidates, key=os.path.getmtime)


def print_row(name, s):
    print(f"{name:<32} {s['success_rate']*100:6.1f}%  {s['avg_steps']:8.1f}  "
          f"{s['avg_steps_success']:10.1f}  {s['worst_steps']:6d}  {s['std_steps']:6.1f}")


def main():
    parser = argparse.ArgumentParser(description="在固定的起始狀態上評估策略")
    parser.add_argument("q_tables", nargs="*", help="Q-table 檔案（.npy），不給就用最新的")
    parser.add_argument("--episodes", type=int, default=100, help="評估幾個起始狀態（預設 100）")
    parser.add_argument("--seed-start", type=int, default=0, help="seed 從多少開始（預設 0）")
    args = parser.parse_args()

    q_files = args.q_tables or [newest_q_table()]
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))

    env = make_env()
    low, high = env.observation_space.low, env.observation_space.high

    policies = {"random": make_random_policy(0), "rule": rule_policy}
    for i, f in enumerate(q_files):
        name = f"Q: {os.path.basename(f)}"
        if name in policies:                          # 同名檔案（不同資料夾）也要分開
            name = f"{name} #{i + 1}"
        policies[name] = make_q_policy(np.load(f), low, high)

    print(f"環境: {ENV_ID}, goal_velocity={GOAL_VELOCITY}")
    print(f"起始狀態: seed {seeds[0]} ~ {seeds[-1]}（共 {len(seeds)} 個）\n")
    print(f"{'policy':<32} {'success':>7}  {'avg steps':>8}  {'avg (succ)':>10}  {'worst':>6}  {'std':>6}")
    print("-" * 80)

    results, summaries = {}, {}
    for name, policy in policies.items():
        results[name] = evaluate(policy, seeds, env)
        summaries[name] = summarize(results[name])
        print_row(name, summaries[name])
    env.close()

    # 多個 Q-table：算平均 ± 標準差（不同訓練 seed 之間的差異）
    q_names = [k for k in summaries if k.startswith("Q: ")]
    if len(q_names) > 1:
        print("-" * 80)
        for key, label in [("success_rate", "success rate"), ("avg_steps", "avg steps"), ("worst_steps", "worst steps")]:
            vals = np.array([summaries[k][key] for k in q_names], dtype=float)
            if key == "success_rate":
                vals = vals * 100
            print(f"  Q-table 平均（{len(q_names)} 個） {label:<13}: {vals.mean():7.1f} ± {vals.std():.1f}")

    # 每回合的原始結果存成 CSV，之後要重新統計或畫圖都不用重跑
    os.makedirs(RESULT_DIR, exist_ok=True)
    out = os.path.join(RESULT_DIR, datetime.now().strftime("eval_%Y%m%d_%H%M%S_%f.csv"))
    with open(out, "w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["policy", "seed", "steps", "success", "reward"])
        for name, r in results.items():
            for i in range(len(seeds)):
                writer.writerow([name, r["seed"][i], r["steps"][i], int(r["success"][i]), r["reward"][i]])
    print(f"\n每回合結果存到: {out}")


if __name__ == "__main__":
    main()
