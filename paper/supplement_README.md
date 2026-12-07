# Supplementary code and data

Anonymous supplement for "Ordinal Credit Assignment: Multi-Step Reinforcement Learning from Comparisons Alone".
Some internal notes and pre-registration files are written in Chinese; their decision rules are summarized in English in Appendix E of the paper.

## Layout

- `clean/` — all small-network experiments (Sections 5.1–5.5, 5.7–5.8).
  - `phase_a.py`, `phase_b.py`: the comparison update, its critic variants, PPO, GRPO, GiGPO, SPO.
  - `rm.py` (reward model + PPO), `goal.py` (MiniGrid), `budget.py`, `corr.py` (label noise), `basin.py`, `conf.py`, `disc.py`, `bandit_pair.py`.
  - `calib_*.py`, `judge_left.py`, `lunar_left.py`: LLM-judge calibration and LunarLeft training.
  - `theory_check.py`, `theory_check2.py`: numerical checks of Theorem 1 and Proposition 6.
  - `cross_start_check.py`, `cross_start_prereg.md`, `xstart_analyze.py`: comparisons without a shared initial state (appendix); runs use `phase_b.py --start ... --offset ...`.
  - `*_prereg.md`: pre-registration files, each written before its runs.
  - `jobs_*.txt`: exact command lines of every run; `run_jobs.sh <script> <jobs file> <parallelism>` runs them.
  - `results/`: raw per-seed logs (CSV) and the cached judge requests and responses (`cache_*.jsonl`).
  - `paper_assets.py`: regenerates every table and figure of the paper from `results/`.
- `llm/` — WebShop experiments (Section 5.6).
  - `pair_adv.py`: comparison advantages for GiGPO-style groups (`pair_gigpo`, `pair_gigpo_lex`); `test_pair_adv.py`: unit tests.
  - `verl_patch/pair.patch`: patch to verl-agent (applied to a fixed upstream commit; see `server/setup.sh`).
  - `server/`, `baseten/`, `sagemaker/`: setup and launch scripts for one-GPU runs.
  - `prereg*.md`, `results/*.md`: pre-registrations and results; `analyze_d4.py`: analysis of the tie-break variant.

## Environment

Python 3.12 with numpy 2.5, scipy 1.18, pandas 3.1, torch 2.14, gymnasium 1.4 (Box2D, MuJoCo 3), minigrid 3.2, matplotlib 3.11.
LLM-judge scripts read an API key from a local file at run time; cached responses allow the analyses to be rerun without calls.

## Reproducing the tables

    cd clean && python paper_assets.py
