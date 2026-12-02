"""商品页锚状态的合成模拟：比较"直接购买"与"点选项再购买"两类动作拿到的优势（回合项 + 步项，w=1）。
每组 8 条轨迹都到达同一商品页；一半直接购买（回合 3 步），一半点一次选项再购买（4 步）；
点选项以概率 p 点对（task score 1.0，奖励 10），否则与不点相同（部分分 s，奖励 10s）。"""
import sys; sys.path.insert(0, 'llm')
import numpy as np
import importlib.util, types; sys.modules["torch"]=types.SimpleNamespace(nn=types.SimpleNamespace(Module=object)); sys.modules["torch.nn"]=sys.modules["torch"].nn
from pair_adv import compare_norm, group_indices, batch_scale

def run(p, gamma, s=0.75, groups=2000, n=8, seed=0):
    rng = np.random.default_rng(seed)
    R_all, G_all, uid, anc, kind = [], [], [], [], []
    for g in range(groups):
        for i in range(n):
            opt = i % 2 == 1
            r = 10.0 if (opt and rng.random() < p) else 10 * s
            steps = 4 if opt else 3          # 搜索、点商品、(点选项)、购买
            for t in range(steps):          # 每个步样本：回合回报 R、折扣回报 G_t、锚观测
                R_all.append(r); G_all.append(r * gamma ** (steps - 1 - t))
                uid.append(g); anc.append(('item' if t == 1 else f'{t}_{i}')); kind.append((opt, t))
    R, G = np.array(R_all), np.array(G_all)
    uid, anc = np.array(uid), np.array(anc, dtype=object)
    # GiGPO mean_norm：回合项跨步组内减均值；步项在 (组, 锚观测) 内减均值
    def mean_norm(x, groups):
        A = np.zeros(len(x))
        for idx in groups.values():
            if len(idx) > 1: A[idx] = x[idx] - x[idx].mean()
        return A
    gg, ga = group_indices(uid), group_indices(uid, anc)
    A_gigpo = mean_norm(R, gg) + mean_norm(G, ga)
    A_pair = batch_scale(compare_norm(R, gg) + compare_norm(G, ga))
    item = np.array([k[1] == 1 for k in kind]); opt = np.array([k[0] for k in kind])
    # 商品页上的决策（t=1 的动作）：点选项 vs 直接购买，两者平均优势之差（>0 表示鼓励点选项）
    d = lambda A: A[item & opt].mean() - A[item & ~opt].mean()
    return d(A_gigpo), d(A_pair)

for gamma in (0.95, 1.0):
    print(f'gamma={gamma}   p    GiGPO差     pair差')
    for p in (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        a, b = run(p, gamma); print(f'          {p:4.2f}  {a:+8.3f}  {b:+8.3f}')
