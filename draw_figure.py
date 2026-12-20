"""
一次畫出所有圖。

只靠 Q-table 就能畫的：action map、value map、軌跡圖
需要訓練時另外存檔才能畫的（檔案不存在就跳過）：
    <名稱>_rewards.npy    每回合的累積 reward（list → np.save）          → 學習曲線
    <名稱>_visits.npy     (m, n) 每格被走過幾次                          → 造訪次數圖
    <名稱>_snapshots.npz  np.savez(..., snapshots=..., episodes=...)    → 價值地圖快照
<名稱> 跟 Q-table 的檔名相同（不含 .npy），放在同一個資料夾。
"""
import glob
import os

import numpy as np

from charts import (plot_action_map, plot_learning_curve, plot_trajectories,
                    plot_value_map, plot_value_snapshots, plot_visit_counts)
from evaluation import make_env, make_q_policy, rule_policy, run_episode

Q_DIR = "/home/lin/Machine_Learning/final/q_table"
Q_FILE = None          # None = 自動選最新的 Q-table；也可以直接指定路徑
TRAJ_SEED = 0          # 畫軌跡時用的起始狀態（固定 seed，兩條軌跡才從同一點出發）


# ---------- 找 Q-table ----------
if Q_FILE is None:
    candidates = [f for f in glob.glob(os.path.join(Q_DIR, "*.npy"))
                  if not f.endswith(("_rewards.npy", "_visits.npy"))]
    if not candidates:
        raise FileNotFoundError(f"{Q_DIR} 裡找不到 Q-table")
    Q_FILE = max(candidates, key=os.path.getmtime)

name = os.path.splitext(os.path.basename(Q_FILE))[0]
base = os.path.join(os.path.dirname(Q_FILE), name)
out_dir = os.path.join("/home/lin/Machine_Learning/final/figures", name.replace(" ", "_").replace(":", ""))
os.makedirs(out_dir, exist_ok=True)

q_table = np.load(Q_FILE)
print(f"Q-table: {Q_FILE}  shape={q_table.shape}")
print(f"圖會存到: {out_dir}\n")

env = make_env()
low, high = env.observation_space.low, env.observation_space.high


def out(filename):
    return os.path.join(out_dir, filename)


# ---------- 1. 只需要 Q-table 的圖 ----------
plot_action_map(q_table, low, high, save_path=out("action_map.png"))
plot_value_map(q_table, low, high, save_path=out("value_map.png"))


# ---------- 2. 軌跡：Q-learning 學到的策略 vs. 你的規則 ----------
q_policy = make_q_policy(q_table, low, high)

trajectories = {}
for label, policy in [("Q-learning", q_policy), ("rule", rule_policy)]:
    steps, ok, _, (positions, velocities) = run_episode(env, policy, TRAJ_SEED)
    result = "success" if ok else "time out"
    print(f"  軌跡 {label:<10}: {steps} 步, {result}")
    trajectories[f"{label}, {result}"] = (positions, velocities)
plot_trajectories(trajectories, q_table, low, high, save_path=out("trajectories.png"))


# ---------- 3. 需要訓練紀錄的圖（有檔案才畫） ----------
def optional(path, what):
    if os.path.exists(path):
        return True
    print(f"  跳過 {what}：找不到 {path}")
    return False


if optional(base + "_rewards.npy", "學習曲線"):
    plot_learning_curve(np.load(base + "_rewards.npy"), save_path=out("learning_curve.png"))

if optional(base + "_visits.npy", "造訪次數圖"):
    plot_visit_counts(np.load(base + "_visits.npy"), low, high, save_path=out("visit_counts.png"))

if optional(base + "_snapshots.npz", "價值地圖快照"):
    data = np.load(base + "_snapshots.npz")
    plot_value_snapshots(list(data["snapshots"]), list(data["episodes"]), low, high,
                         save_path=out("value_snapshots.png"))

env.close()
