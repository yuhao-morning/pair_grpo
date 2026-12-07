# Ordinal Credit Assignment: Multi-Step RL from Comparisons Alone

Code, raw results and pre-registration files for the paper.

The method trains a policy from pairwise comparisons only. It needs no reward values and no critic. $K$ trajectories are rolled out from a shared initial state. At each step $t$, the remaining trajectories (reward-to-go from $t$) are compared, and each $\pm 1$ label is used as the advantage of that step in a PPO-clip update.

Some internal notes and pre-registration files are written in Chinese. Their decision rules are summarized in English in the paper's appendix.

## Layout

- `clean/`: all small-network experiments (CartPole, Acrobot, LunarLander, Hopper, HalfCheetah, MiniGrid).
  - `phase_a.py`, `phase_b.py`: the comparison update and its critic variants, plus the baselines PPO, GRPO, GiGPO and SPO.
    - `phase_b.py --start {shared,other,matched} --offset L` runs the experiment without a shared initial state (appendix).
  - Other experiments:
    - `rm.py`: reward model + PPO.
    - `goal.py`: MiniGrid.
    - `budget.py`, `corr.py` (label noise), `basin.py`, `conf.py`, `disc.py`, `bandit_pair.py`.
  - LLM-judge calibration and LunarLeft training: `calib_*.py`, `judge_left.py`, `lunar_left.py`.
  - Numerical checks of the theory:
    - `theory_check.py`, `theory_check2.py`: Theorem 1 and Proposition 6.
    - `cross_start_check.py`: the setting without a shared initial state, by exact enumeration.
  - `*_prereg.md`: pre-registration files. Each was written before its runs.
  - `jobs_*.txt`: the exact command line of every run.
  - `results/`: raw per-seed logs (CSV) and cached judge requests and responses (`cache_*.jsonl`).
  - `paper_assets.py`: regenerates every table and figure of the paper from `results/`.
- `llm/`: WebShop experiments with verl-agent.
  - `pair_adv.py`: comparison advantages for GiGPO-style groups. `test_pair_adv.py` holds its unit tests.
  - `verl_patch/pair.patch`: patch to verl-agent, applied to a fixed upstream commit (see `server/setup.sh`).
  - `server/`, `baseten/`, `sagemaker/`: setup and launch scripts.
  - `prereg*.md`, `results/*.md`: pre-registrations and results.
- `paper/`: LaTeX source. `make_supplement.sh` builds the anonymous supplement from tracked files.
- `legacy/`: early prototypes. They are not used by the paper.

## Environment

Python 3.12 with:

- numpy 2.5, scipy 1.18, pandas 3.1
- torch 2.14
- gymnasium 1.4 (Box2D, MuJoCo 3), minigrid 3.2
- matplotlib 3.11

Scripts in `clean/` expect a virtual environment at `.venv/` in the repository root.

LLM-judge scripts read an API key from a local file at run time. Cached responses let the analyses run without any calls.

## Usage

Run one job:

```bash
cd clean
python phase_b.py --env LunarLander-v3 --algo pair_step --seed 0 --steps 2000000 --lr 3e-4 --epochs 4 --tag best --out results/best
```

Run every job in a jobs file, with 8 in parallel:

```bash
cd clean
./run_jobs.sh phase_b.py jobs_best.txt 8
```

Regenerate the tables and figures from the logged results:

```bash
cd clean
python paper_assets.py
```
