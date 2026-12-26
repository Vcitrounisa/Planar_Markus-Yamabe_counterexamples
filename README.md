# Planar Markus–Yamabe counterexamples

Computational supplement to *Explicit planar Markus–Yamabe counterexamples with certified topological horseshoes* by Didier Sornette, Giuseppe Petrillo and Vincenzo Citro.

The archive contains the charts, interval certificates and Python programs for the kicked twist and the Gaussian map. The checks use the supplied charts directly. They do not require a new search for periodic orbits or a new numerical construction of the charts.

## Reproduce the results

Extract the ZIP. Open a terminal in the directory containing this file. The commands below use a POSIX shell and CPython 3.14.4. The verification programs require only NumPy in addition to the Python standard library.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --full --jobs 4
```

A successful run ends with `PASS: full verification`. Use `--jobs 1` on a machine with limited resources. The program checks the file manifest, copies the numerical inputs and programs into a temporary directory, runs the checks there and removes that copy on exit. The files distributed in this archive remain unchanged.

| Command | Scope |
| --- | --- |
| `python reproduce.py --integrity-only` | Compare every listed file with its SHA-256 digest. No external Python packages are needed. |
| `python reproduce.py` | Recompute the fixed-parameter, periodic, robustness and analytical checks. Audit the interval partition, graph and stored uniform results. |
| `python reproduce.py --full` | Also recompute all 6,600 uniform covering relations from the original charts. |

Run Python with assertions enabled. Do not use `-O`, `-OO` or `PYTHONOPTIMIZE`. The interval routines require IEEE 754 binary64, round-to-nearest arithmetic and gradual underflow. Disable fast-math and flush-to-zero modes. Decimal parameter strings represent exact rationals. Chart entries represent their rounded binary64 values.

## Expected results

| System | Relations | Loop lengths | Iterate for the two-shift |
| --- | ---: | --- | ---: |
| Kicked twist, τ = 0 | 33 | 5 and 40 | 40 |
| Kicked twist, τ = 0.01 | 33 | 5 and 40 | 40 |
| Gaussian map, a = 2 and b = 0.994009 | 22 | 6 and 40 | 46 |
| Kicked twist, 0 ≤ τ ≤ 0.01 | 200 × 33 | 5 and 40 | 40 |

The endpoint τ = 0 is area preserving. The Gaussian file stem `gauss_0.0` is a naming convention. The Gaussian parameters are defined in `code/maps.py`.

The uniform check covers the closed intervals [j/20000, (j+1)/20000] for j = 0,…,199. The archived minimum unstable and stable margins exceed 0.377 and 0.115, respectively. The branch separation bound exceeds 2.810. The periodic checks certify six cases. The 20 analytical checks include the entropy lower bounds 0.04173 and 0.03911 per original iterate for the twist and Gaussian map, respectively.

## Locate the evidence

All paths in this table are relative to `code/`.

| Manuscript result | Inputs and programs | Reference output |
| --- | --- | --- |
| Fixed-parameter coverings and branch separation | `twist_0.json`, `twist_0.01.json`, `gauss_0.0.json`, `verify_certificate.py` | Matching `*_verified.json` and `.log` files |
| Uniform certificates | `uniform/box_NNN.json`, `verify_uniform.py`, `check_uniform_archive.py` | `uniform/box_NNN_log.json`, `uniform/summary.json`, `uniform.log` |
| Periodic orbits and stability | `periodic_data.json`, `verify_periodic.py` | `periodic_verified.json`, `periodic.log` |
| Perturbation tolerances | `robustness_bounds.py` uses the fixed-parameter outputs | `robustness_verified.json` |
| Analytical inequalities and entropy estimates | `analytic_bounds.py` | `analytic_verified.json`, `analytic.log` |

The file `uniform/audit_summary.json` records the original audit of the stored logs. Its `rerun` field is false. A full recomputation writes a new summary with `rerun` true in the temporary copy. The root file `uniform-rerun.json` records a full recomputation with four workers using Python 3.14.4 and NumPy 2.4.4. All three minima match the stored audit. The modules `ia.py`, `maps.py` and `cover.py` implement interval arithmetic, map evaluations and covering tests.

The original reference calculations used Python 3.13.5 and NumPy 2.3.5. The supplied requirements pin the versions used for the verification rerun with Python 3.14.4. Values in `approx_multipliers` are numerical estimates. Their final digits may vary across platforms. The interval tests determine the certified classifications.

## Regenerate Figure 1

Install the optional packages and make sure LaTeX with AMS math fonts and packages is available on the command line. From the archive root, run

```sh
python -m pip install -r requirements-optional.txt
python code/make_figure.py --out figure-recomputed.pdf
```

Compare the output with `figures/fig1_horseshoes.pdf`. The figure visualizes floating-point trajectories and chart images. The interval certificates supply the rigorous bounds.

## Optional numerical design

Work in a separate copy for these experiments. Some programs overwrite data files. The original design used SciPy 1.17.0. The optional requirements include SciPy for experimentation and Matplotlib for the figure.

- `rebuild.py` uses the starting guesses in `plot_centers.json`, multiple shooting and optimization to propose charts.
- `verify_uniform.py --boxes 200 --jobs 4 --data-dir new-uniform` constructs and checks parameter-dependent charts from the endpoint data.
- `verify_periodic.py --design` replaces the candidate periodic points and checks them.

Numerical design can give different charts on different systems. Use the archived inputs for direct verification of the reported results.

## Citation

Didier Sornette, Giuseppe Petrillo and Vincenzo Citro. Computational supplement to “Explicit planar Markus–Yamabe counterexamples with certified topological horseshoes”. Version 1.0.0. GitHub. <https://github.com/Vcitrounisa/Planar_Markus-Yamabe_counterexamples>. Please include the commit identifier of the version used.

## Licenses

The license depends on the file. The two licenses apply to separate parts of this release.

| Files | License |
| --- | --- |
| All Python scripts, including `reproduce.py` and `code/*.py`, both requirements files, `README.md` and `SHA256SUMS` | [MIT](LICENSES/MIT.txt) |
| All JSON files, including `uniform-rerun.json` and the contents of `code/uniform/`, all numerical logs and `figures/fig1_horseshoes.pdf` | [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) |

See [the attribution notice](LICENSES/CC-BY-4.0.txt) for data and figure reuse. The license texts and notices retain their respective terms. External dependencies are distributed separately under their own licenses.
