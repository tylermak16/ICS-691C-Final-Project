# How Does Learning Feedback Shape Compositional Generalization in Transformers?

**Tyler Mak · ICS 691C · Generative AI Models · Fall 2026**

[Read the final report](report/ICS-691C-Final-Report.pdf) · [Study protocol](STUDY_PROTOCOL.md) · [Learning curves](results/2026-12-07/learning_efficiency.pdf) · [Controlled evaluation](results/2026-12-07/controlled_depth_generalization.pdf)

Can a Transformer reuse a learned lookup operation when familiar bindings appear in new combinations or a problem requires more steps? Given 16 shuffled bindings and a query such as `A`, the model must follow references such as `A → C → F → 4` and predict `4`. The reference trajectory supplies training labels only.

## Quick end-to-end example (CPU)

From the repository root, run this command with [uv](https://docs.astral.sh/uv/) installed. No NVIDIA GPU, full study environment or saved checkpoint is required.

```sh
uv run scripts/quick_demo.py
```

Allow about a minute on the original laptop. The first run downloads dependencies, so timing depends on the connection and CPU. With the full environment already active, use `python scripts/quick_demo.py` instead.

1. Generate 384 balanced Experiment B training examples and 96 separate validation examples with seed 11.
2. Train the same three-layer model for 100 updates per feedback condition with matched initialization and batch order.
3. Reload each checkpoint and evaluate on 32 fresh examples per depth from 1 through 8 for each of the original and two-chain tests.
4. Compare the two printed accuracy tables with the query-blind largest-basin baseline. The two-chain ceiling of 50% is an expectation. A small sample can exceed it.

Each invocation creates a fresh folder under `outputs/quick_demo/` containing the split manifest, compressed data, per-condition checkpoints, logs, learning curves and `results.json`. The script prints the results path. Add `--steps 5` for a shorter smoke test.

**Scope:** This example exercises the pipeline. Low accuracy is expected after only 100 updates. Use the [saved study results](#results) for the scientific comparison and [full reproduction](#reproduce-the-study) for the original training budget.


## Design

Experiment A trained on 32,768 three-lookup examples. Experiment B trained on 32,769 examples divided equally across one, two and three lookups. Each distribution used three matched seeds (11, 22, 33) and the same three-layer encoder across feedback conditions.

| Feedback | Layer 1 target | Layer 2 target | Layer 3 target |
| --- | --- | --- | --- |
| Final only | — | — | 4 |
| Repeated final | 4 | 4 | 4 |
| Intermediate | C | F | 4 |

Each run used 20,000 AdamW updates with batch size 32. Cross-entropy was averaged over supervised heads. After a shorter chain ended, intermediate targets repeated its terminal value. The final checkpoint was evaluated separately at each depth from one through eight.

## Results

Intermediate feedback reached 95% depth-three validation accuracy in Experiment B after 3,583 updates on average, compared with 7,917 for final-only and 15,333 for repeated-final supervision. [Threshold records](results/2026-12-07/efficiency_thresholds_aggregate.csv)

| Training | Feedback | Original depth 3 | Two-chain depth 8 |
| --- | --- | ---: | ---: |
| A | Final only | 94.1 ± 1.8 | 49.3 ± 0.6 |
| A | Repeated final | 69.0 ± 1.7 | 49.2 ± 0.9 |
| A | Intermediate | 100.0 ± 0.0 | 24.4 ± 1.6 |
| B | Final only | 99.9 ± 0.1 | 37.4 ± 5.6 |
| B | Repeated final | 97.9 ± 2.0 | 50.2 ± 1.5 |
| B | Intermediate | 100.0 ± 0.1 | 20.1 ± 6.3 |

Test accuracy in percent, mean ± sample standard deviation across three seeds. The columns differ in both depth and graph construction. See [original results](results/2026-12-07/accuracy_aggregate.csv) and [control results](results/2026-12-07/controlled_accuracy_aggregate.csv) for comparisons at equal depths.

On the original depth-eight test a rule that ignored the query reached 100% by choosing the value reached by the most variables. The two-chain control gives a query-blind predictor a 50% expected ceiling. Faster learning at familiar depths did not establish reliable length extrapolation.

## Verify the submitted results

Run this from the repository root with Python 3.13. It uses only the standard library and requires no GPU.

```powershell
python scripts/check_results.py
```

This checks the [snapshot](results/2026-12-07/SNAPSHOT.json) and recomputes the 48 original-test accuracy means and sample standard deviations from per-run counts. Raw datasets, checkpoints and event logs are excluded. The [results directory](results/2026-12-07/) contains the measured tables, figures, validation decisions and original audit records. Historical commit identifiers in those records refer to the research workspace.

## Set up training and tests

The full study targets Windows x86-64, CPython 3.13.14 and an NVIDIA GPU with a CUDA 13.0-compatible driver. The original system used an RTX 4060 Laptop GPU with 8 GB VRAM, driver 595.79 and PyTorch 2.14.1+cu130. The Windows wheel includes the CUDA runtime. Allow several GB for the environment and generated artifacts.

From the repository root in PowerShell, use [uv](https://docs.astral.sh/uv/) and the pinned dependencies.

```powershell
uv venv .venv --python 3.13.14
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
$python = ".\.venv\Scripts\python.exe"
& $python -m pytest -q
& $python scripts/reproduce.py preflight
```

Alternatively, `uv sync --locked` installs the project environment from [uv.lock](uv.lock). The full test suite includes CUDA autograd, data integrity, target isolation, checkpoint resume and matched comparisons. Preflight trains each condition on a tiny sample to check memorization. Its accuracy is a correctness check.

## Reproduce the study

```powershell
& $python scripts/reproduce.py all
```

The [driver](scripts/reproduce.py) runs preflight, trains 18 models through 5,000, 10,000 and 20,000 updates, verifies matching, runs held-out evaluations, trains eight seed-11 sensitivity variants and produces figures and diagnostics. Allow several hours on comparable hardware. Results and timing can vary across hardware and software versions.

- Use `train` in place of `all` to stop before test evaluation. Rerun after interruption to resume from saved checkpoints.
- Use `evaluate` after all 18 primary models reach 20,000 updates. This stage includes the sensitivity runs and exploratory interventions.
- Inspect `outputs/study_table/analysis/` for regenerated CSVs and figures. The saved submission snapshot stays unchanged. Use a fresh checkout for an independent run.
- [configs/study_table.yaml](configs/study_table.yaml) records the selected settings. The driver passes the frozen settings through the experiment CLI and its defaults. The flat-token calibration and pilot configurations are historical comparisons.

## Repository guide

| Path | Contents |
| --- | --- |
| [report](report/) | Final PDF and LaTeX source. Run `pdflatex -jobname=ICS-691C-Final-Report report.tex` from this folder. |
| [data.py](src/compositional_generalization/data.py) and [experiment_data.py](src/compositional_generalization/experiment_data.py) | Generator, reference solver, splits and input encoding |
| [transformer.py](src/compositional_generalization/models/transformer.py) | Paired binding encoder and prediction heads |
| [experiments.py](src/compositional_generalization/experiments.py) and [runner.py](src/compositional_generalization/training/runner.py) | Feedback objectives, training, validation and checkpoints |
| [shortcut_controls.py](src/compositional_generalization/shortcut_controls.py) and [composition.py](src/compositional_generalization/composition.py) | Query controls and fixed-depth recombination tests |
| [tests](tests/) | Automated correctness and reproducibility tests |

The task builds on [Wu, Geiger and Millière (2025)](https://proceedings.mlr.press/v267/wu25j.html). The report describes the adaptation of [Keysers et al. (2020)](https://arxiv.org/abs/1912.09713) and the limitations of the compositional evaluation.
