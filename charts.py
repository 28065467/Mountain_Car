import numpy as np
import matplotlib
matplotlib.use("Agg")            # SSH / 沒有螢幕也能存圖
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def _unvisited_mask(q_table):
    """
    回傳 shape (m, n) 的 True/False 陣列：True = 這格從來沒被更新過。
    所有圖都用這個函式，所以只要在這裡寫一次。
    """
    # TODO: 這是跟 Q-learning 有關的邏輯，留給你寫（一行就夠）
    #       提示：看 q_table，不是 argmax 的結果；np.all 有 axis 參數
    return np.all(np.where(q_table == 0 , True , False),axis=2)
    raise NotImplementedError("請先完成 charts.py 裡的 _unvisited_mask")


def _state_value(q_table):
    """每格的 max_a Q(s, a)，shape (m, n)"""
    return np.max(q_table, axis=-1)


def plot_action_map(q_table, low, high, save_path="action_map.png", title="Learned action map (gray = unvisited)"):
    """
    畫出每個 (velocity, position) 格子選哪個 action。

    q_table   : shape (m, n, 3)，m = velocity 格數、n = position 格數
    low, high : env.observation_space.low / .high
    save_path : 圖存檔的路徑
    """
    # ---------- 1. 每格選哪個 action ----------
    action_map = np.argmax(q_table, axis=-1)   # 沿 action 維度取最大，得到 (m, n)

    # ---------- 2. 遮掉沒走過的格子 ----------
    unvisited = _unvisited_mask(q_table)
    action_map = np.ma.masked_where(unvisited, action_map)

    # ---------- 3. 畫圖 ----------
    cmap = ListedColormap(["#257de0", "#f47230", "#00b894"])   # 0=左, 1=不推, 2=右
    cmap.set_bad("#e0e0e0")                                   # 沒走過的格子：淺灰

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(
        action_map,
        cmap=cmap, vmin=-0.5, vmax=2.5,         # 讓 0/1/2 剛好落在三種顏色正中間
        origin='lower',                         # 第 0 列（velocity 最小）畫在下面
        extent=[low[0], high[0], low[1], high[1]],  # [position 最小, 最大, velocity 最小, 最大]
        aspect="auto",                          # 兩軸範圍差很多，不加這個圖會被壓成一條線
        interpolation="nearest",                # 格子邊界保持銳利
    )

    # 參考線
    ax.axhline(0, color="#666666", linewidth=1, linestyle="--")       # velocity = 0
    ax.axvline(-0.52, color="#666666", linewidth=1, linestyle=":")    # 谷底

    # 標籤
    ax.set_xlabel("position")
    ax.set_ylabel("velocity")
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(["0: push left", "1: no push", "2: push right"])

    # ---------- 4. 存檔 ----------
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"saved {save_path}")


# =====================================================================
# 共用：把一張 (m, n) 的格子圖畫在 ax 上（座標、方向跟 action map 一樣）
# =====================================================================
def _draw_grid(ax, grid, low, high, cmap, norm=None, vmin=None, vmax=None):
    im = ax.imshow(
        grid,
        cmap=cmap, norm=norm, vmin=vmin, vmax=vmax,
        origin="lower",
        extent=[low[0], high[0], low[1], high[1]],
        aspect="auto",
        interpolation="nearest",
    )
    ax.axhline(0, color="#666666", linewidth=1, linestyle="--")       # velocity = 0
    ax.axvline(-0.52, color="#666666", linewidth=1, linestyle=":")    # 谷底
    ax.set_xlabel("position")
    ax.set_ylabel("velocity")
    return im


# =====================================================================
# 學習曲線
# =====================================================================
def plot_learning_curve(rewards, window=100, save_path="learning_curve.png"):
    """
    rewards : 每回合的累積 reward（list 或 array）
    window  : 移動平均的視窗大小
    """
    rewards = np.asarray(rewards, dtype=float)
    episodes = np.arange(1, len(rewards) + 1)

    # ---------- 移動平均 ----------
    kernel = np.ones(window) / window
    # "valid"：只在湊滿一整個視窗的地方算平均，前 window-1 回合不畫平均線
    # 第 k 個平均值 = 第 k ~ k+window-1 回合的平均，畫在視窗的最後一回合上
    if len(rewards) >= window:
        smooth = np.convolve(rewards, kernel, mode="valid")
        smooth_x = episodes[window - 1:]
    else:
        smooth, smooth_x = np.array([]), np.array([])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(episodes, rewards, color="#84b9f3", linewidth=1, alpha=0.5, label="per episode")
    ax.plot(smooth_x, smooth, color="#257de0", linewidth=2, label=f"moving average ({window})")
    ax.axhline(-200, color="#666666", linewidth=1, linestyle="--")   # 失敗 = -200

    ax.set_xlabel("episode")
    ax.set_ylabel("total reward")
    ax.set_title("Learning curve")
    ax.grid(True, color="#e0e0e0", linewidth=0.8)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"saved {save_path}")


# =====================================================================
# 圖 A：造訪次數
# =====================================================================
def plot_visit_counts(visits, low, high, save_path="visit_counts.png"):
    """
    visits : shape (m, n)，每格被走過幾次
             （要在 q-learning.py 訓練時自己數：每走一步，在對應的格子 +1）
    """
    from matplotlib.colors import LogNorm

    # ---------- log 刻度不能畫 0 ----------
    zero = (visits == 0)                        # log(0) 不存在，0 次的格子遮掉
    grid = np.ma.masked_where(zero, visits)

    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#e0e0e0")                     # 0 次：淺灰

    fig, ax = plt.subplots(figsize=(7, 5))
    im = _draw_grid(ax, grid, low, high, cmap, norm=LogNorm())
    ax.set_title("State visit counts (log scale, gray = never visited)")
    fig.colorbar(im, ax=ax, label="visits")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"saved {save_path}")


# =====================================================================
# 圖 C：價值地圖
# =====================================================================
def plot_value_map(q_table, low, high, save_path="value_map.png", title="State value  max_a Q(s,a)  (gray = unvisited)"):
    """
    每格畫 max_a Q(s, a)：越接近 0 = 離終點越近。
    """
    value = _state_value(q_table)
    unvisited = _unvisited_mask(q_table)
    grid = np.ma.masked_where(unvisited, value)

    cmap = plt.get_cmap("Blues").copy()         # 越深 = 值越大（越接近 0，越好）
    cmap.set_bad("#e0e0e0")

    fig, ax = plt.subplots(figsize=(7, 5))
    im = _draw_grid(ax, grid, low, high, cmap)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="max Q")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"saved {save_path}")


# =====================================================================
# 圖 D：在相空間上疊軌跡
# =====================================================================
def plot_trajectories(trajectories, q_table, low, high, save_path="trajectories.png"):
    """
    trajectories : dict，例如 {"Q-learning": (positions, velocities), "rule": (positions, velocities)}
                   每條軌跡是一回合裡每一步的 position / velocity（list 或 array）
                   最多放 2~3 條，不然會看不清楚
    q_table      : 背景畫價值地圖（灰階），讓軌跡顏色突出
    """
    colors = ["#257de0", "#f47230", "#00b894"]  # 第 1、2、3 條軌跡

    value = _state_value(q_table)
    unvisited = _unvisited_mask(q_table)
    grid = np.ma.masked_where(unvisited, value)
    cmap = plt.get_cmap("Greys").copy()
    cmap.set_bad("#ffffff")

    fig, ax = plt.subplots(figsize=(7, 5))
    im = _draw_grid(ax, grid, low, high, cmap)
    fig.colorbar(im, ax=ax, label="max Q (background)")

    for (name, (positions, velocities)), color in zip(trajectories.items(), colors):
        x = np.asarray(positions)               # 橫軸 position
        y = np.asarray(velocities)              # 縱軸 velocity
        ax.plot(x, y, color=color, linewidth=2, label=f"{name} ({len(positions)} steps)")
        ax.plot(x[0], y[0], "o", color=color, markersize=8, markeredgecolor="white")   # 起點
        ax.plot(x[-1], y[-1], "s", color=color, markersize=8, markeredgecolor="white") # 終點

    ax.set_title("Trajectories in phase space  (o = start, ■ = end)")
    ax.legend(frameon=True, framealpha=0.9, loc="lower right")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"saved {save_path}")


# =====================================================================
# 快照：價值地圖隨訓練的變化
# =====================================================================
def plot_value_snapshots(snapshots, episodes, low, high, save_path="value_snapshots.png"):
    """
    snapshots : list，每個元素是某個回合時 q_table 的「副本」
    episodes  : list，對應的回合數，例如 [500, 1000, 2000, 3000, 5000]
    """
    k = len(snapshots)
    values, masks = [], []
    for q in snapshots:
        values.append(_state_value(q))
        masks.append(_unvisited_mask(q))

    # ---------- 所有子圖共用同一個顏色範圍 ----------
    # 所有子圖共用同一個顏色範圍，不同回合的同一個顏色才代表同一個值，才能互相比較
    visited_values = [v[~m] for v, m in zip(values, masks) if (~m).any()]
    vmin = min(v.min() for v in visited_values) if visited_values else -1.0
    vmax = 0.0                                  # MountainCar 的 Q 值不會超過 0

    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#e0e0e0")

    fig, axes = plt.subplots(1, k, figsize=(3.2 * k, 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, value, mask, ep in zip(axes, values, masks, episodes):
        im = _draw_grid(ax, np.ma.masked_where(mask, value), low, high, cmap, vmin=vmin, vmax=vmax)
        ax.set_title(f"episode {ep}")
    for ax in axes[1:]:
        ax.set_ylabel("")
    fig.colorbar(im, ax=axes, label="max Q", shrink=0.85)

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {save_path}")
