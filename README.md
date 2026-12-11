# AT-NNGP: Adaptive Tapered Nearest Neighbor Gaussian Processes

Research code accompanying:

> Hanandeh, A. A., Shehab, B. A. S., and Obeidat, M. A., "Adaptive Tapered
> Nearest Neighbor Gaussian Processes with Information-Loss-Controlled
> Sparsity for Large Nonstationary Spatial Datasets," submitted to
> *Computers & Geosciences*.

This repository contains the source code and the result files used to
produce the controlled simulation study, the matched dense/block solver
check, the two-cluster stress experiments, and the Bayesian finite-grid and
continuous-parameter MCMC experiments reported in the article and in
Supplement sections S2-S3.

## Quick start

```bash
pip install -r requirements.txt
python quickstart.py
```

`quickstart.py` is a short smoke test, not a reproduction of any specific
number in the paper. On small synthetic examples it checks that (1) the
adaptive selection procedure never exceeds its own Kullback-Leibler
information-loss tolerance and never costs more than the untapered
reference, and (2) the dense and block-factorized solves of the identical
residual-tapered covariance agree to numerical precision. It finishes in
well under a minute on ordinary hardware (most of that time is one-time
Numba compilation) and prints `Quick-start checks passed.` on success.

## Requirements

Python 3.10 or later. The reported experiments were run with Python 3.13;
the code has also been re-verified end to end on Python 3.13.18 with the
package versions pinned as a floor in `requirements.txt` (NumPy 2.5.3, SciPy
1.18.1, Numba 0.68.1, Matplotlib 3.11.2). `pandas` is listed as optional in
`requirements.txt`: it is only imported by an unused branch of
`benchmark.py` (see below) and is not needed to run anything documented in
this README.

## How the scripts fit together

`adaptive_benchmark.py` is the base module. The other simulation scripts
import from it, directly or indirectly, so all files must stay in the same
directory:

```
adaptive_benchmark.py          base module -- taper/plan/solve kernels, the
                                adaptive radius+cap+Wendland-taper selection
                                procedure (calibrate), neighbor search, field
                                simulation, scoring
        |
        +-- residual_benchmark.py   adds the target-preserving residual-block
        |                           taper (residual_coeff, augment) and the
        |                           two-cluster stress experiment (stress())
        |         |
        |         +-- block_solver_check.py   matched dense-vs-block solver
        |         |                           check behind the paper's
        |         |                           dense/block timing comparison
        |         |
        |         +-- grid_bayes.py           Bayesian finite-grid response
        |                   |                 experiment with KL screening
        |                   |
        |                   +-- adaptive_mcmc.py   continuous-parameter
        |                                          Metropolis-Hastings
        |                                          sampling and diagnostics

benchmark.py            standalone -- earlier one-level-partition Bayesian
                         response-Vecchia comparison reported in Supplement
                         S3 (models G/P/R/T). Also accepts an optional CSV
                         path as its first command-line argument to run an
                         additional California-housing comparison; that
                         branch (and its pandas dependency) is not used
                         anywhere in the article or supplement and does not
                         run unless you pass that argument yourself.
adaptive_figures.py      standalone -- reads the JSON/.npz result files
                         listed below and produces the adaptive-method
                         figures and LaTeX table fragments used in the
                         article and supplement
plot_amortization.py     standalone, no data dependency -- redraws the
                         break-even timing curve from values quoted directly
                         in the paper; performs no new computation
trace_figure.py          standalone -- reads adaptive_mcmc_region*.npz and
                         plots the posterior trace figure
```

`quickstart.py` imports `adaptive_benchmark`, `residual_benchmark` and
`block_solver_check` and runs each at a much smaller scale than the
experiments below, purely as an installation check.

**Working-directory note:** every script except `plot_amortization.py` and
`trace_figure.py` resolves its input/output paths relative to its own file
location, so it can be run from anywhere. `plot_amortization.py` and
`trace_figure.py` use plain relative filenames, so run them with this
repository's root as the current directory (as shown below).

## Reproducing the experiments

Each entry point below can be run directly and writes its own result
file(s) next to the scripts. Running time varies widely: `block_solver_check.py`
finishes in seconds, while the full `adaptive_benchmark.py` sweep and the
MCMC chains in `adaptive_mcmc.py` are the slowest steps and can take from
several minutes to on the order of an hour depending on hardware.

```bash
python adaptive_benchmark.py     # -> adaptive_results.json
python residual_benchmark.py     # -> residual_results.json, stress_results.json, stress_raw.json
python block_solver_check.py     # -> solver_results.json
python grid_bayes.py             # -> grid_results.json
python adaptive_mcmc.py          # -> adaptive_mcmc_results.json, adaptive_mcmc_region0.npz, adaptive_mcmc_region1.npz
python benchmark.py              # -> new_results.json  (Supplement S3 comparison)
python adaptive_figures.py       # reads the result files above -> figures (.pdf/.png) + a LaTeX table-fragment file
python plot_amortization.py      # -> adaptive_amortization.pdf, adaptive_amortization.png
python trace_figure.py           # reads adaptive_mcmc_region{0,1}.npz -> adaptive_mcmc_trace.pdf, adaptive_mcmc_trace.png
```

Random seeds are fixed in each script. Re-running on the same package
versions reproduces the reported results up to floating-point rounding and,
for the MCMC chains, ordinary Monte Carlo variation between runs; the
information-loss (KL) and accuracy results do not depend on hardware, but
the wall-clock timings in the paper were measured on the hosts described in
the article and will differ on other machines.

The JSON and `.npz` files already included in this repository (listed in
the commands above) are the actual outputs that were used to produce the
article's tables and figures. They let the tables, figures and
`adaptive_figures.py`/`plot_amortization.py`/`trace_figure.py` be inspected
or re-plotted without re-running the simulations, which take considerably
longer, in particular for the MCMC experiments.

Generated figure files (`.pdf`/`.png`) are not stored in this repository
because they are fully reproducible from the included result files via
`adaptive_figures.py`, `plot_amortization.py` and `trace_figure.py`.

## What is not included

Source code for the exploratory fixed-taper likelihood comparisons and the
Meuse River application discussed in Supplement S4 is not included: as
stated in the supplement itself, executable source and complete hardware
records for that separate, earlier analysis were not retained. The Meuse
dataset is third-party public data distributed in the R packages `sp` and
`gstat` and is not redistributed here.

## License

See `LICENSE` (MIT).

## Citation

If you use this code, please cite the article above once it is published;
until then, please cite it as a submitted manuscript to *Computers &
Geosciences*.
