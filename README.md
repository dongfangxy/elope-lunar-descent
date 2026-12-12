# Velocity estimation during simulated lunar descent

An event camera may record thousands of features over a descent but provide few matches at a critical time. This repository lets you estimate three-dimensional velocity from events, attitude and range, and test how the timing of missing visual matches changes the error.

[How to cite](#how-to-cite) · [BibTeX](CITATION.bib)

![Projected events from a simulated lunar descent and the change in gap ordering](docs/overview.jpg)

On the 28 labelled ELOPE descents, early gaps caused the largest average increase in velocity error in metres per second. With the same estimated velocities, dividing each error by altitude made late gaps more costly on average. The experiment removes constraints from the final fit. It does not simulate complete camera failure.

## First place on the ELOPE postmortem leaderboard

On 12 December 2026, Chengxi Zhang ranked **first** on the [ESA ELOPE postmortem leaderboard](https://kelvins.esa.int/elope/leaderboard/postmortem-leaderboard) with a score of **0.0007696360321433254**. The error was 25.33% lower than Team HRI's previous leading score of 0.0010306832672219081.

[![ESA Kelvins ELOPE postmortem leaderboard on 12 December 2026 showing Chengxi Zhang in first place, followed by Team HRI and jango](docs/elope-postmortem-leaderboard-2026-12-12.png)](docs/elope-postmortem-leaderboard-2026-12-12.png)

The [archived result](result/receipt.json) records the postmortem ranking. SOMIS-LAB won the [original competition](https://kelvins.esa.int/elope/leaderboard/results).

## Verify the results

With Python 3.13 and NumPy, the first check needs only the files in this repository. It verifies the common match counts, the reported bootstrap intervals, the covariance identity, the prediction fingerprint and the relative reduction.

~~~sh
python -m pip install -r requirements.txt
python -B check_results.py
python -B replay.py --test-math
~~~

## Replay the estimator

Download the [original ELOPE v1 data](https://doi.org/10.5281/zenodo.15421707). The archive elope_dataset.zip is 828,412,901 bytes and its Zenodo MD5 is 0c615af5ce9fcc5f68f9ccce015693be. Extract the train and test directories under project/elope_dataset, or set ELOPE_DATA to the absolute path of their parent. The data remain read-only. [Per-file SHA-256 hashes](data_manifest.csv) cover all 93 sequences.

~~~sh
python -B verify_data.py
python -B replay.py
~~~

The replay starts with the archived initial velocity estimates, then recomputes event matches, trajectory fits, motion compensation, range-footprint depths and the final combined estimates. It writes to a new rerun directory and compares the result with the recorded predictions. The tested Windows environment used Python 3.13.7, NumPy 2.4.4, SciPy 1.16.1 and OpenCV 5.0.0. Different library builds may produce slightly different results. Hidden test errors cannot be computed locally.

The [submitted JSON](project/experiment_archive/2026-12-12/exp18-dynamics-bundle/results/multiscale_terrain.json) has SHA-256 2113c5e174f1546b4a2fe2f14b8805ab0c583342172b548afa93032a6b1b5fb0. The [estimator source](project/experiment_archive/2026-12-12/exp18-dynamics-bundle/code/) uses relative paths to the shared geometry and matching modules. The [earlier model code](baselines/) is provided for comparison. The main replay does not retrain the initial velocity predictor or make a submission.

## Reproduce the comparisons

Use a working copy to regenerate the derived arrays. Keep ELOPE18_RESULT_DIR unset. The commands below use the public dataset and the included intermediates. Skip the first four commands when using the stored fits. The 28 labelled descents were used during development. These comparisons measure sensitivity within that set.

~~~sh
python -B analysis/controls.py
python -B analysis/support.py
python -B analysis/position.py
python -B analysis/count_locked.py
python -B analysis/summary.py
python -B analysis/location_stats.py
python -B analysis/extension.py
python -B check_results.py
~~~

The [common-count experiment](analysis/count_locked.py) fixes the match budget across four conditions within each descent, separation and gap length. Use [count_locked_effects.csv](analysis/source_data/count_locked_effects.csv) for the paired estimates and [weight_sweep.csv](analysis/source_data/weight_sweep.csv) for the weighting analysis. The earlier position experiment used separate budgets. Its data are kept for comparison.

## Rebuild figures and tables

Use Arial or an equivalent local font. The scripts write to paper/ unless ELOPE_PAPER specifies another output folder. The [optional Blender illustration](art/README.md) is included as a PNG and does not enter any calculation.

~~~sh
python -B analysis/main_graphs.py
python -B analysis/panels.py
python -B analysis/appendix.py
python -B analysis/overview.py
python -B analysis/data_tables.py
~~~

See the [implementation notes](IMPLEMENTATION.md), [data dictionary](DATA_DICTIONARY.md), [software licence](LICENSE) and [data attribution](ATTRIBUTION.md). Code and original documentation are MIT licensed. ELOPE data and derived numeric products are CC BY 4.0.

## How to cite

For the method and findings, cite the submitted manuscript.

> Zhang, C., Dai, M. & Wu, J. Predicted motion improves visual matching and velocity estimation during simulated lunar descent. Manuscript submitted to *npj Space Exploration* (2026).

If you use the code, also cite the version you used.

> ELOPE contributors. *ELOPE lunar descent velocity estimation and visual gap analysis*. [Version 1.0.0](https://github.com/dongfangxy/elope-lunar-descent/tree/v1.0.0) (2026).

[BibTeX for both works](CITATION.bib) · [Citation metadata](CITATION.cff)

Please also credit the [ELOPE dataset](https://doi.org/10.5281/zenodo.15421707) and the [original challenge paper by Fanti et al.](https://doi.org/10.1038/s44453-026-00033-0) when using the benchmark.
