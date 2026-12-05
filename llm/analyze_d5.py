"""prereg D5 的分析（写于任何 ALFWorld 结果出来之前）。
用法：.venv/bin/python -I llm/analyze_d5.py <日志目录>
目录下每个运行一个子目录 alf_gigpo_s{k}/、alf_pair_gigpo_lex_s{k}/，内含 train.log、eval1.log、eval2.log。
种子取 s1–s8（或第 5 节定规模后的 s1–s6）；门槛运行 alf_gigpo_s0 单独报告，不进检验。"""
import re, sys
from pathlib import Path
import numpy as np
from scipy import stats

MARGIN = -7.0
BAD = 75.0
ARMS = ('alf_gigpo', 'alf_pair_gigpo_lex')


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    d = a.mean() - b.mean()
    return d, se, df


def last_val(f):
    """评测日志最后一行 val 指标 → dict。"""
    line = [l for l in open(f, errors='ignore') if re.search(r'step:\d+ - val', l)][-1]
    line = re.sub(r'\x1b\[[0-9;]*m', '', line)
    return {k: float(v) for k, v in re.findall(r'(val/[^:]+?):([-\d.]+)', line)}


def train_len(f, a=100, b=150):
    v = [float(m.group(2)) for l in open(f, errors='ignore')
         if (m := re.search(r'step:(\d+) .*episode/length/mean:([\d.]+)', l)) and a <= int(m.group(1)) <= b]
    return float(np.mean(v)) if v else np.nan, len(v)


def run(d):
    ev = [last_val(d / f'eval{r}.log') for r in (1, 2)]
    m = lambda k: np.mean([e.get(k, np.nan) for e in ev])
    L, n = train_len(d / 'train.log')
    sub = {k[4:-13]: 100 * m(k) for k in ev[0] if k.endswith('_success_rate') and k != 'val/success_rate'}
    return dict(score=100 * m('val/success_rate'), val_len=m('val/episode_length/mean'),
                at_max=m('val/len_at_max_frac'), train_len=L, n=n, sub=sub)


def main(root):
    root = Path(root)
    g0 = root / 'alf_gigpo_s0'
    if g0.exists():
        r = run(g0)
        print(f"门槛运行 alf_gigpo_s0：主指标 {r['score']:.1f}（门槛 ≥ 80）→ {'通过' if r['score'] >= 80 else '不通过'}\n")
    res = {}
    for arm in ARMS:
        seeds = sorted(int(p.name.rsplit('_s', 1)[1]) for p in root.glob(f'{arm}_s*') if p.name.rsplit('_s', 1)[1] != '0')
        res[arm] = {s: run(root / f'{arm}_s{s}') for s in seeds}
    assert set(res[ARMS[0]]) == set(res[ARMS[1]]), '两臂种子不一致'
    print('臂                   种子  主指标  评测长度  撞上限  训练长度(100–150)')
    for arm in ARMS:
        for s, r in res[arm].items():
            print(f"{arm:20s} s{s}  {r['score']:6.1f}  {r['val_len']:6.2f}  {r['at_max']:.3f}  {r['train_len']:.2f} (n={r['n']})")
    g = [r['score'] for r in res['alf_gigpo'].values()]
    x = [r['score'] for r in res['alf_pair_gigpo_lex'].values()]
    print(f'\n每臂 {len(g)} 个种子。gigpo {np.mean(g):.1f} ± {np.std(g, ddof=1):.1f}；lex {np.mean(x):.1f} ± {np.std(x, ddof=1):.1f}')
    d, se, df = welch(x, g)
    lb = d - stats.t.ppf(0.95, df) * se
    lo, hi = d - stats.t.ppf(0.975, df) * se, d + stats.t.ppf(0.975, df) * se
    print(f'H5  lex − gigpo = {d:+.2f}，SE {se:.2f}，df {df:.1f}，单侧 95% 下界 {lb:+.2f} → {"成立" if lb > MARGIN else "不成立"}（界 {MARGIN}）')
    print(f'描述  均值差 95% 区间 [{lo:+.2f}, {hi:+.2f}]；差种子（< {BAD:.0f}）gigpo {sum(v < BAD for v in g)}，lex {sum(v < BAD for v in x)}')
    for arm in ARMS:
        rs = list(res[arm].values())
        print(f"描述  {arm}：评测长度 {np.mean([r['val_len'] for r in rs]):.2f}，撞上限 {np.mean([r['at_max'] for r in rs]):.3f}，"
              f"训练长度 {np.mean([r['train_len'] for r in rs]):.2f}")
        tasks = sorted(rs[0]['sub'])
        print('      子任务 ' + '，'.join(f"{t} {np.mean([r['sub'].get(t, np.nan) for r in rs]):.1f}" for t in tasks))


if __name__ == '__main__':
    main(sys.argv[1])
