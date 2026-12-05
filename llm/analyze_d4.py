"""prereg D4 的分析（写于任何 pair_gigpo_lex 结果出来之前）。
用法：.venv/bin/python -I llm/analyze_d4.py <日志目录>，目录下每个种子一个子目录 pair_gigpo_lex_s{1..8}/，内含 train.log、eval1.log、eval2.log。
基线数字取自已有结果（results/d2.md 与 D2/E1 训练日志），固定写在这里，不重新挑选。"""
import re, sys
from pathlib import Path
import numpy as np
from scipy import stats

# 主指标（第 150 步检查点，500 目标 × 2 遍的 task score 平均 ×100），results/d2.md
GIGPO = [87.1, 86.3, 88.9, 86.2, 87.5, 86.6, 86.2, 86.3]
PAIR_G1 = [83.4, 86.7, 86.1, 87.5, 88.0, 87.8, 72.4, 85.5]
# 训练第 100–150 步平均回合长度，pair_gigpo_g1 s1–s8（E1/D2 训练日志）
PAIR_G1_LEN = [7.01, 7.01, 8.56, 6.07, 7.42, 6.78, 7.14, 6.58]
MARGIN = -3.8


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    d = a.mean() - b.mean()
    return d, se, df, d - stats.t.ppf(0.95, df) * se   # 单侧 95% 下界


def last_val(f):
    """评测日志最后一行 val 指标 → dict。"""
    line = [l for l in open(f, errors='ignore') if re.search(r'step:\d+ - val', l)][-1]
    line = re.sub(r'\x1b\[[0-9;]*m', '', line)
    return {k: float(v) for k, v in re.findall(r'(val/[^:]+?):([-\d.]+)', line)}


def train_len(f, a=100, b=150):
    v = []
    for l in open(f, errors='ignore'):
        m = re.search(r'step:(\d+) .*episode/length/mean:([\d.]+)', l)
        if m and a <= int(m.group(1)) <= b:
            v.append(float(m.group(2)))
    return float(np.mean(v)), len(v)


def main(root):
    root = Path(root)
    rows = []
    for s in range(1, 9):
        d = root / f'pair_gigpo_lex_s{s}'
        ev = [last_val(d / f'eval{r}.log') for r in (1, 2)]
        score = 100 * np.mean([e['val/webshop_task_score (not success_rate)'] for e in ev])
        gap = np.mean([e['val/text/test_score'] / 10 - e['val/webshop_task_score (not success_rate)'] for e in ev])
        L, n = train_len(d / 'train.log')
        rows.append(dict(seed=s, score=score, succ=np.mean([e['val/success_rate'] for e in ev]), gap=gap,
                         val_len=np.mean([e.get('val/episode_length/mean', np.nan) for e in ev]),
                         at_max=np.mean([e.get('val/len_at_max_frac', np.nan) for e in ev]), train_len=L, n=n))
    print('种子  主指标  成功率  加权差   评测长度  撞上限  训练长度(100–150)')
    for r in rows:
        print(f"s{r['seed']}  {r['score']:6.1f}  {r['succ']:.3f}  {r['gap']:+.4f}  {r['val_len']:6.2f}  {r['at_max']:.3f}  {r['train_len']:.2f} (n={r['n']})")
    lex = [r['score'] for r in rows]
    print(f'\npair_gigpo_lex 主指标 {np.mean(lex):.1f} ± {np.std(lex, ddof=1):.1f}；gigpo {np.mean(GIGPO):.1f} ± {np.std(GIGPO, ddof=1):.1f}；'
          f'pair_gigpo_g1 {np.mean(PAIR_G1):.1f} ± {np.std(PAIR_G1, ddof=1):.1f}')
    d, se, df, lb = welch(lex, GIGPO)
    print(f'H4  lex − gigpo = {d:+.2f}，SE {se:.2f}，df {df:.1f}，单侧 95% 下界 {lb:+.2f} → {"成立" if lb > MARGIN else "不成立"}（界 {MARGIN}）')
    L = [r['train_len'] for r in rows]
    d, se, df, _ = welch(L, PAIR_G1_LEN)
    p = stats.t.cdf(d / se, df)
    print(f'M1  训练长度 lex − pair_g1 = {d:+.2f} 步（{np.mean(L):.2f} vs {np.mean(PAIR_G1_LEN):.2f}），单侧 p = {p:.4f} → {"成立" if p < 0.05 else "不成立"}')
    d, se, df, _ = welch(lex, PAIR_G1)
    print(f'描述  lex − pair_g1 主指标 {d:+.2f}（SE {se:.2f}）；差种子（<80）lex {sum(x < 80 for x in lex)}/8，pair_g1 {sum(x < 80 for x in PAIR_G1)}/8')


if __name__ == '__main__':
    main(sys.argv[1])
