"""cross_start_prereg.md 的分析（写于正式运行前）。用法：python xstart_analyze.py"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
R = Path(__file__).parent / 'results' / 'xstart' / 'LunarLander-v3'
ARMS = ['A', 'A4', 'B', 'C', 'D', 'E', 'F', 'G']
DIR = {k: ('pcrit_res_' if k == 'G' else 'pair_step_') + k for k in ARMS}
STEPS = 2_000_000


def metrics(f):
    d = pd.read_csv(f)
    fin = d.loc[d.step > 0.9 * STEPS, 'reward'].mean()
    grid = np.linspace(0, STEPS, 51)[1:]
    return fin, np.interp(grid, d.step, d.reward).mean(), d.reward.iloc[0]


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); m = len(ps); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj


v = {a: np.array([metrics(f) for f in sorted((R / DIR[a]).glob('seed*.csv'))]) for a in ARMS}
R0 = np.concatenate([v[a][:, 2] for a in ARMS if len(v[a])]).mean()
for a in ARMS:
    if len(v[a]):
        x = v[a][:, 0]; ci = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        print(f'{a:3s} n={len(x):2d}  final {x.mean():7.1f} ± {ci:5.1f} (95% CI)  AUC {v[a][:, 1].mean():7.1f}  提升占 A 的 {(x.mean() - R0) / (v["A"][:, 0].mean() - R0):.0%}')
print(f'R0（第一批平均）= {R0:.1f}')
tests = [('H1 A vs B', 'A', 'B'), ('H2 A vs D', 'A', 'D'), ('H3 F vs D', 'F', 'D')]
ps = [stats.ttest_ind(v[x][:, 0], v[y][:, 0], equal_var=False).pvalue for _, x, y in tests]
for (n, x, y), p, pa in zip(tests, ps, holm(np.array(ps))):
    print(f'{n}: 差 {v[x][:, 0].mean() - v[y][:, 0].mean():+7.1f}  p={p:.4f}  Holm {pa:.4f}')
for n, x, y in [('C vs A', 'C', 'A'), ('E vs C', 'E', 'C'), ('G vs D', 'G', 'D'), ('A4 vs A', 'A4', 'A')]:
    p = stats.ttest_ind(v[x][:, 0], v[y][:, 0], equal_var=False).pvalue
    print(f'[描述] {n}: 差 {v[x][:, 0].mean() - v[y][:, 0].mean():+7.1f}  p={p:.4f}')
A_, D_, F_ = (v[k][:, 0].mean() for k in 'ADF')
print(f'判定量：D 提升占 A 的 {(D_ - R0) / (A_ - R0):.0%}（阈值 <70%）；(F−D)/(A−D) = {(F_ - D_) / (A_ - D_):.2f}（阈值 ≥0.5）')
