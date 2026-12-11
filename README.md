# Safe Navigation with Koopman Operators and Conformal Prediction

This is my course project for **EE6434: Data-Driven Control and Learning** at IIT Madras. I reproduced (and then poked at) the paper:

> Liang, Yang, Cai & Vasile, *Safe Navigation in Dynamic Environments Using Data-Driven Koopman Operators and Conformal Prediction*, American Control Conference (ACC), 2026, pp. 1725–1731. [arXiv:2504.00352](https://arxiv.org/abs/2504.00352)

The authors didn't release code, so everything here is my own independent reimplementation, written from scratch in Python. No code from the original authors was used.

## The idea in 30 seconds

A robot has to reach targets while dodging moving obstacles, and we don't know its equations: we only have recorded data. The paper does two things:

1. **Koopman operators** make the learned model *linear*, so the MPC controller becomes a quadratic program that solves in about 2 ms.
2. **Conformal prediction** measures how wrong that model is. You record the model's errors over many runs, sort them, and take the 98th-percentile one, call it *Q*. Then you **make every obstacle bigger by Q** and plan around the bigger obstacles. The paper's Theorem 1 shows the real robot then stays safe with probability at least 98% at each step.

## What I found

| Experiment | Result |
|---|---|
| Navigation among moving obstacles (paper Fig. 2) | All targets reached, no collisions, ~2.4 ms per MPC step |
| Effect of the confidence level (paper Fig. 3) | 98%: no collisions. 0% (no margin): 22 collision steps, up to 11 cm deep |
| **100-run Monte Carlo** (not in the paper) | Runs with a collision: **0 / 3 / 9 / 11%** at 98 / 50 / 10 / 0% confidence |
| Reference generator (paper Fig. 4) | Without it the robot stalls in front of the obstacle; with it, smooth detour in 2.1 s |
| Linear vs nonlinear obstacle constraints | 42% faster with linear constraints (paper: 26%), and a QP solver is ~8× faster again |

Three things I learned along the way:

- **The paper's model form can't steer this robot.** With `z⁺ = Az + Bu` and a fixed `B`, the model can't know which way the robot is facing, so its error is a full step (5 cm) and it never reaches the goal. A **bilinear Koopman model**, `z⁺ = Az + B(z)u` with `B(z) = [B₁z  B₂z]`, fixes this and is almost exact. The paper's deep (neural-network) version only partly gets around it, through its nonlinear decoder.
- **The reference generator mostly matters because of how the obstacle constraints are built.** If each future step gets its own wall placed along the plan, the MPC finds the detour on its own.
- **The 98% guarantee is really for the next step only.** It holds 99% of the time one step ahead, but only 28% of the time ten steps ahead. A margin that grows along the horizon brings this back to 97.5%, at the cost of about 20% slower trips.

<p align="center">
  <img src="results/fig2_navigation.png" width="40%">
  <img src="results/fig3_deep_koopman.png" width="55%">
</p>

## Running it

You'll need Python 3.10+.

```bash
pip install -r requirements.txt

python scripts/01_fit_koopman.py        # model accuracy: linear vs bilinear EDMD           (~1 min)
python scripts/02_experiments.py        # Figs. 2-4, Monte Carlo, coverage check            (~25 min)
python scripts/02_experiments.py --quick  #   ...just the figures, skip the Monte Carlo      (~6 min)
python scripts/03_fig4_paper_halfspace.py  # Fig. 4 with the paper's wall construction     (~1 min)
python scripts/04_timing.py             # linear vs nonlinear constraint timing (IPOPT)     (~3 min)
python scripts/05_deep_koopman.py       # deep Koopman: train, calibrate, evaluate          (~30 min)
```

Everything is seeded, so you should get the same numbers. Outputs go to `results/`.

## What's in here

```
kcp/            the library
  dynamics.py     unicycle model and data collection
  koopman.py      EDMD (linear and bilinear)
  deepkoopman.py  deep Koopman model (JAX)
  conformal.py    conformal quantiles and margins
  obstacles.py    moving obstacles and the half-space (wall) approximation
  mpc.py          the MPC, as a QP (CVXPY + OSQP)
  nlmpc.py        the same MPC in CasADi/IPOPT, for the timing comparison
  reference.py    sampling-based reference generator
  sim.py          noisy robot, closed loop, calibration
scripts/        the experiments above
results/        figures and JSON summaries from my runs
slides/         the presentation (Beamer source + compiled PDF)
docs/           a short explainer and a longer companion "textbook" for the paper
```

## Where I had to fill in the gaps

The paper leaves several things unspecified, so I made these choices:

- **Model:** bilinear EDMD as my main model (11 features), plus the paper's deep Koopman (11 features, JAX) for comparison.
- **Decoder:** the state is kept inside the features, so reading the position back out is linear and the MPC stays a QP. For deep Koopman, I linearise the decoder at each step.
- **Noise:** the simulated robot has actuator noise (0.3 m/s on speed, 0.5 rad/s on turn rate). Without it, the margin is a few millimetres and the confidence levels look identical.
- **Calibration:** 400 independent runs, with one error per run taken at a random time step, to keep the errors exchangeable.
- **Reference generator:** sampling-based. It tries 72 directions and picks the clear one closest to the goal.
- **Obstacles:** predicted at constant velocity.
- **Solver:** OSQP (the paper used Gurobi).

## Slides

`slides/presentation.tex` is the Beamer source of my talk. The comparison slides show the paper's figures next to mine. I haven't included the paper's figures here because they belong to the authors. To see them, save them as `slides/figs/paper_figure_2.png`, `paper_figure_3.png` and `paper_figure_4.png`; until then, the slides show a grey placeholder.

## License

The code is released under the [MIT License](LICENSE). The slides, documents and my figures are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original method is from Liang et al.; please cite their paper if you use this work.

```bibtex
@inproceedings{liang2026safe,
  title     = {Safe Navigation in Dynamic Environments Using Data-Driven Koopman Operators and Conformal Prediction},
  author    = {Liang, Kaier and Yang, Guang and Cai, Mingyu and Vasile, Cristian-Ioan},
  booktitle = {American Control Conference (ACC)},
  pages     = {1725--1731},
  year      = {2026},
  note      = {arXiv:2504.00352}
}
```
