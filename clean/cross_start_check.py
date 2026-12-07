"""起点不同时的逐步比较更新：精确验证（穷举，不抽样）。K = 2，无提前终止（c_t = 1）。

对手起点规则 rule(s0) 给出对手起点的分布，只依赖自己的起点：
  shared  对手与自己同起点（论文设定）
  pooled  对手起点独立地从 ρ 抽（不可重置但起点可能重复）
  other   对手起点从 ρ 抽但不等于自己（每条轨迹起点唯一的极限）
  matched 给定的配对表（只依赖起点的匹配）
策略按 (起点, t, s) 分开参数的 tabular softmax。

检查：
 1. 期望更新 = 穷举所有轨迹对得到的 E[g]，与公式 K Σ_t E[u_t^{s0}(G_t) ∇log π] 一致（u 用该规则下的对手池）。
 2. 只依赖状态的基线 b(s_t, s'_t) 不改变 E[g]。
 3. 最优策略加 ε 扰动时，偏离动作 logit 的漂移 = −K ρ(s0) ε(1−ε)·m，m = u(G*) − u(Q(a'))
    = Pr(G'∈[Q(a'),G*]) + Pr(G'∈(Q(a'),G*))；pooled 下 m ≥ w（同起点对手占比）> 0，other 下 m 可以为 0（饱和）。
"""
import itertools

import numpy as np

H, S, A = 3, 3, 2


def traj_dist(theta, nxt, rew, s0):
    out = []
    for acts in itertools.product(range(A), repeat=H):
        s, p, st = s0, 1.0, []
        for t, a in enumerate(acts):
            z = theta[s0, t, s]
            pr = np.exp(z - z.max()); pr /= pr.sum()
            p *= pr[a]
            st.append((t, s, a, rew[t, s, a]))
            s = nxt[t, s, a]
        if p > 1e-300:
            out.append((p, st))
    return out


def rtg(st, t):
    return sum(r for (_, _, _, r) in st[t:])


def score(theta, s0, st):
    g = np.zeros_like(theta)
    for (t, s, a, _) in st:
        z = theta[s0, t, s]; pr = np.exp(z - z.max()); pr /= pr.sum()
        g[s0, t, s] -= pr; g[s0, t, s, a] += 1
    return g


def opp_dist(rule, s0, rho, match):
    n = len(rho)
    if rule == 'shared': q = np.eye(n)[s0]
    elif rule == 'pooled': q = rho.copy()
    elif rule == 'other': q = rho * (np.arange(n) != s0); q = q / q.sum()
    else: q = np.eye(n)[match[s0]]
    return q


def exact_Eg(theta, nxt, rew, rho, rule, match=None, base=None):
    """穷举轨迹对：E[g]，K=2，Â^i_t = sign(G^i_t − G^j_t) − b(s^i_t, s^j_t)。"""
    D = [traj_dist(theta, nxt, rew, s0) for s0 in range(len(rho))]
    Eg = np.zeros_like(theta)
    for s0 in range(len(rho)):
        q = opp_dist(rule, s0, rho, match)
        for p, st in D[s0]:
            sc_t = {}
            for s1 in range(len(rho)):
                if q[s1] == 0: continue
                for p2, st2 in D[s1]:
                    w = rho[s0] * p * q[s1] * p2
                    for (t, s, a, _) in st:
                        adv = np.sign(rtg(st, t) - rtg(st2, t))
                        if base is not None: adv -= base[s, st2[t][1]]
                        if t not in sc_t:
                            z = theta[s0, t, s]; pr = np.exp(z - z.max()); pr /= pr.sum()
                            v = np.zeros(A) - pr; v[a] += 1; sc_t[t] = v
                        Eg[s0, t, s] += w * adv * sc_t[t]
    return 2 * Eg   # 两条轨迹可交换（各自起点规则对称时）；这里只把 i 当作"自己"，乘 K=2


def formula_Eg(theta, nxt, rew, rho, rule, match=None):
    D = [traj_dist(theta, nxt, rew, s0) for s0 in range(len(rho))]
    Eg = np.zeros_like(theta)
    for s0 in range(len(rho)):
        q = opp_dist(rule, s0, rho, match)
        pool = [(q[s1] * p2, st2) for s1 in range(len(rho)) if q[s1] > 0 for p2, st2 in D[s1]]
        u = lambda x, t: sum(w * np.sign(x - rtg(st2, t)) for w, st2 in pool)
        for p, st in D[s0]:
            for (t, s, a, _) in st:
                z = theta[s0, t, s]; pr = np.exp(z - z.max()); pr /= pr.sum()
                v = np.zeros(A) - pr; v[a] += 1
                Eg[s0, t, s] += rho[s0] * p * u(rtg(st, t), t) * v
    return 2 * Eg


def main():
    rng = np.random.default_rng(0)
    # 1, 2：公式与穷举一致；状态基线不改变期望
    err1 = err2 = 0.0
    for trial in range(30):
        n0 = rng.integers(2, 4)
        nxt = rng.integers(S, size=(H, S, A)); rew = rng.integers(-2, 3, size=(H, S, A)).astype(float)
        rho = rng.dirichlet(np.ones(n0)); theta = rng.normal(size=(n0, H, S, A))
        match = rng.permutation(n0)
        base = rng.normal(size=(S, S))
        for rule in ('shared', 'pooled', 'other', 'matched'):
            # 起点 s0 映射到初始状态 s0 % S
            nx = nxt; th = theta
            e = exact_Eg(th, nx, rew, rho, rule, match); f = formula_Eg(th, nx, rew, rho, rule, match)
            err1 = max(err1, np.abs(e - f).max())
            eb = exact_Eg(th, nx, rew, rho, rule, match, base)
            err2 = max(err2, np.abs(e - eb).max())
    print(f'1. 公式 vs 穷举 最大误差 {err1:.2e}')
    print(f'2. 加状态基线前后 最大差 {err2:.2e}')

    # 3：饱和例子。两个起点，H=1 一步决策：起点 0 的回报 ∈ {0, 1}，起点 1 的回报 ∈ {10, 11}。
    eps = 0.1
    nxt1 = np.zeros((H, S, A), int); rew1 = np.zeros((H, S, A))
    rew1[0, 0] = [1, 0]; rew1[0, 1] = [11, 10]            # 动作 0 最优；只有 t=0 有奖励
    big = 30.0
    theta = np.zeros((2, H, S, A)); theta[:, 0, :, 0] = np.log((1 - eps) / eps)   # 动作 1 概率 ε
    rho = np.array([0.5, 0.5])
    print('3. 起点 0 处偏离动作（动作 1）的 logit 漂移：')
    for rule in ('shared', 'pooled', 'other'):
        g = formula_Eg(theta, nxt1, rew1, rho, rule)
        print(f'   {rule:7s} {g[0, 0, 0, 1]: .4f}   （共享起点时 −K ρ ε(1−ε) = {-2 * eps * (1 - eps) * 0.5: .4f}）')
    # 匹配：四个起点，0/1 回报区间重叠（0,1 vs 0.5,1.5），2/3 重叠（10,11 vs 10.5,11.5）
    S4 = 4
    nxt4 = np.zeros((H, S4, A), int); rew4 = np.zeros((H, S4, A))
    rew4[0, 0] = [1, 0]; rew4[0, 1] = [1.5, 0.5]; rew4[0, 2] = [11, 10]; rew4[0, 3] = [11.5, 10.5]
    theta4 = np.zeros((4, H, S4, A)); theta4[:, 0, :, 0] = np.log((1 - eps) / eps)
    rho4 = np.ones(4) / 4

    for rule, m in (('shared', None), ('other', None), ('matched', np.array([1, 0, 3, 2]))):
        g = formula_Eg(theta4, nxt4, rew4, rho4, rule, m)
        print(f'   4 起点 {rule:7s} 起点 0 偏离动作漂移 {g[0, 0, 0, 1]: .4f}')


if __name__ == '__main__':
    main()
