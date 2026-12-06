"""gap_prereg.md 的分析（写于正式运行前）。用法：python gap_analyze.py"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
R = Path(__file__).parent / 'results' / 'gap'
ARMS = ['grpo_step', 'gmean_step', 'ppo_lam1', 'ppo']
STEPS = 3_000_000


def metrics(f):
    d = pd.read_csv(f)
    fin = d.loc[d.step > 0.9 * STEPS, 'reward'].mean()          # 最后 10% 步数
    grid = np.linspace(0, STEPS, 51)[1:]
    auc = np.interp(grid, d.step, d.reward).mean()                # 50 个等距点的平均
    return fin, auc


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); m = len(ps); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj


for env in ['HalfCheetah-v4', 'Hopper-v4']:
    v = {a: np.array([metrics(f) for f in sorted((R / env / a).glob('seed*.csv'))]) for a in ARMS}
    print(f'== {env}')
    for a in ARMS:
        print(f'  {a:11s} n={len(v[a])}  final {v[a][:, 0].mean():7.0f} ± {v[a][:, 0].std(ddof=1):5.0f}   AUC {v[a][:, 1].mean():7.0f}')
    tot = v['ppo'][:, 0].mean() - v['grpo_step'][:, 0].mean()
    pairs = [('S1 sd 归一化', 'gmean_step', 'grpo_step'), ('S2 基线类型', 'ppo_lam1', 'gmean_step'), ('S3 自举', 'ppo', 'ppo_lam1')]
    ps, rows = [], []
    for name, b, a in pairs:
        t = stats.ttest_ind(v[b][:, 0], v[a][:, 0], equal_var=False)
        d = v[b][:, 0].mean() - v[a][:, 0].mean()
        ps.append(t.pvalue); rows.append((name, d))
    adj = holm(np.array(ps))
    for (name, d), p, pa in zip(rows, ps, adj):
        tag = '主检验' if env.startswith('Half') else '描述'
        print(f'  {name}: 差 {d:+7.0f}（占总差距 {d / tot:+.0%}）  p={p:.4f}  Holm {pa:.4f}  [{tag}]')
    print(f'  总差距 ppo − grpo_step = {tot:+.0f}')
