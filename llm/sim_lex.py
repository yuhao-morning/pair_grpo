"""改进版 pair_gigpo 的合成模拟（免费，无 GPU）：字典序比较 = 先比不打折扣的结果，打平时步数少者胜但只给 ±λ。
两个锚状态场景（每组 8 条轨迹都到达同一锚状态，一半走动作 a、一半走动作 b）：
  A 点选项：a=直接购买（3 步，部分分 s）；b=点一次选项（4 步，以概率 p 点对得满分，否则同 a）。希望 p 稍大于 0 就鼓励 b。
  B 磨蹭：  a=直接往下走（4 步）；b=无用地多走 2 步（6 步），结果分布相同，另以概率 q 拖到上限得 0。希望始终压制 b。
输出"b − a"在锚状态上的平均优势差；所有列都整批除以标准差（GiGPO 实际不缩放，这里只为让各列单位可比：单位是该批优势的标准差）。"""
import sys, types
sys.path.insert(0, 'llm')
sys.modules["torch"] = types.SimpleNamespace(nn=types.SimpleNamespace(Module=object)); sys.modules["torch.nn"] = sys.modules["torch"].nn
import numpy as np
from pair_adv import compare_norm, group_indices, batch_scale


def lex_norm(x, L, groups, lam=0.1, eps=0.0):
    """字典序比较：|x_i − x_j| > eps 时 sign(x_i − x_j)；否则 −λ·sign(L_i − L_j)（剩余步数少者胜）。"""
    A = np.zeros(len(x))
    for idx in groups.values():
        if len(idx) < 2:
            continue
        v, l = x[idx], L[idx]
        d = v[:, None] - v[None, :]
        c = np.where(np.abs(d) > eps, np.sign(d), -lam * np.sign(l[:, None] - l[None, :]))
        A[idx] = c.sum(1) / (len(idx) - 1)
    return A


def mean_norm(x, groups):
    A = np.zeros(len(x))
    for idx in groups.values():
        if len(idx) > 1:
            A[idx] = x[idx] - x[idx].mean()
    return A


def simulate(scenario, p, q=0.0, s=0.75, groups=2000, n=8, seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    rows = []   # (组, 轨迹, t, 总步数, 回合奖励, 动作是 b)
    for g in range(groups):
        for i in range(n):
            b = i % 2 == 1
            if scenario == 'A':
                steps = 4 if b else 3
                r = 10.0 if (b and rng.random() < p) else 10 * s
            else:
                steps = 6 if b else 4
                r = 10.0 if rng.random() < p else 10 * s
                if b and rng.random() < q:
                    r = 0.0
            if r > 0 and noise > 0:          # 部分分的小幅噪声（测试平局阈值）
                r = float(np.clip(r + rng.normal(0, noise), 0, 10))
            for t in range(steps):
                rows.append((g, i, t, steps, r, b))
    g_, i_, t_, st_, r_, b_ = map(np.array, zip(*rows))
    anc = np.array(['anchor' if t == 1 else f'{t}_{i}' for t, i in zip(t_, i_)], dtype=object)
    gg, ga = group_indices(g_), group_indices(g_, anc)
    rem = st_ - t_                           # 从 t 起剩余步数
    G = lambda gam: r_ * gam ** (rem - 1)
    out = {
        'GiGPO γ=.95': batch_scale(mean_norm(r_, gg) + mean_norm(G(0.95), ga)),
        'GiGPO γ=1': batch_scale(mean_norm(r_, gg) + mean_norm(G(1.0), ga)),
        'pair γ=.95': batch_scale(compare_norm(r_, gg) + compare_norm(G(0.95), ga)),
        'pair γ=1': batch_scale(compare_norm(r_, gg) + compare_norm(G(1.0), ga)),
        'lex λ=.1': batch_scale(lex_norm(r_, st_, gg) + lex_norm(G(1.0), rem, ga)),
        'lex λ=.1 ε=.5': batch_scale(lex_norm(r_, st_, gg, eps=0.5) + lex_norm(G(1.0), rem, ga, eps=0.5)),
    }
    at = t_ == 1
    return {k: A[at & b_].mean() - A[at & ~b_].mean() for k, A in out.items()}


def table(title, scenario, ps, **kw):
    print(f'\n{title}')
    rows = [(p, simulate(scenario, p, **kw)) for p in ps]
    keys = list(rows[0][1])
    print('     p  ' + ''.join(f'{k:>15}' for k in keys))
    for p, d in rows:
        print(f'  {p:4.2f}  ' + ''.join(f'{d[k]:+15.3f}' for k in keys))


if __name__ == '__main__':
    table('A 点选项（>0 = 鼓励点选项）', 'A', [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4])
    table('A 点选项，部分分噪声 sd=0.3', 'A', [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4], noise=0.3)
    for q in (0.0, 0.05, 0.2):
        table(f'B 磨蹭，拖到上限概率 q={q}（<0 = 压制磨蹭；第一列是成功率）', 'B', [0.2, 0.5, 0.8], q=q)
