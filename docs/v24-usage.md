# Using DEMI v24

## Installation and synthetic demo

Use Python 3.10 or later. From the repository root, install the package in a Python environment and run the demo:

```bash
python -m pip install .
python -m demi_demo
```

The distribution is named `demi-inference` and the Python import is `demi`. A dedicated environment avoids a name collision with an unrelated project on PyPI. If you have downloaded a wheel from [GitHub Releases](https://github.com/lybargerlanguagelab/demi/releases), install the local file and run the same demo:

```bash
python -m pip install ./demi_inference-24.0.0-py3-none-any.whl
python -m demi_demo
```

The [demo](../demi_demo.py) generates its own synthetic pairwise counts and runs without a database.

| Positive cases | Branch | Score | Probability |
|---:|---|---:|---:|
| 385 | Signed net count with clustered-Poisson probability | 2.000000 | 0.367062 |
| 386 | Direct effects with noisy-OR mediation | 2.069469 | 0.772575 |

## Use DEMI with Codex

The [`demi-v24` skill](../.agents/skills/demi-v24/SKILL.md) is available to Codex from a project checkout. Open that folder in Codex and try:

> Use $demi-v24 to run the synthetic demo and show the score and probability for each branch.

For research inputs, provide the local file paths, the target ID, and the paired case and noncase counts. Supply precomputed temporal scores for a large target. The skill uses the same Python package and guide as the command-line workflow.

## Use your own pairwise data

Use the [input format in the README](../README.md#input-format). The examples below assume the outcome ID is `1000` and the input CSV contains the predictor-to-outcome rows and relevant directed predictor-to-predictor rows. Replace the IDs and paired case and noncase counts with those for your target. A history value of `1` means present, `0` means measured and absent, and an omitted feature is unknown.

### Small targets (385 cases or fewer)

The small branch uses a signed net-count score and needs no temporal order. To request the experimental clustered-Poisson probability, enable `small_sample_probability` and supply the directed predictor pairs with a `phi` column:

```python
import demi
import pandas as pd

edges = pd.read_csv("small_target_edges.csv")
outcome_id = 1000
predictor_pairs = edges.loc[
    edges["target_concept_code_int"].ne(outcome_id),
    ["target_concept_code_int", "concept_code_int", "phi"],
]

model = demi.run_demi(
    edges,
    force_outcome=outcome_id,
    outcome_prior_counts=(385, 900),
    small_sample_probability=True,
    probability_pairwise_df=predictor_pairs,
)
history = {1001: 1, 1002: 0}
print(model["predict_score"](history))
if model["probability_status"] == "available":
    print(model["predict_proba"](history))
else:
    print(model["probability_failure_reason"])
```

A missing directed row in a supplied pairwise table contributes zero phi. If clustering requires pairwise data and the source is missing, the probability is unavailable and the signed-count score remains usable.

### Large targets (386 cases or more)

Supply precomputed temporal scores for the selected predictors, such as Bradley–Terry scores from a matching source population. The probability is the sigmoid of the target prior log-odds plus the direct-effect score.

```python
import demi
import pandas as pd

edges = pd.read_csv("large_target_edges.csv")
order = pd.read_csv("temporal_scores.csv").set_index("concept_code_int")["temporal_order"]

model = demi.run_demi(
    edges,
    force_outcome=1000,
    outcome_prior_counts=(386, 900),
    global_temporal_order=order,
    temporal_order_db_path="",
)
history = {1001: 1, 1002: 0}
print(model["predict_proba"](history))
print(model["predict_score"](history))
print(model["effect_df"])
```

If your authorized SQLite database stores the temporal scores, you can pass its path as `temporal_order_db_path` instead of supplying `global_temporal_order`. The default SQLite table is `demi_temporal_order_optimized`.

## Test and data access

From the repository root, run `python -m unittest discover -s tests -v` to exercise both branches and missing-input behavior. For the v17 paper example and information on access to the study knowledgebase, see the [repository README](../README.md) and [paper reproducibility notes](../paper/REPRODUCIBILITY.md).
