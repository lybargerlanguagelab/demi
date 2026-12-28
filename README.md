# DEMI v24

Direct Effects Multiplicative Inference (DEMI) is a Python library for research on binary clinical outcomes. It uses population-level pairwise counts to score a history of observed clinical concepts. The synthetic demo runs on a local computer with Python, NumPy, and pandas.

## Quick start

From a checkout of this repository, use a fresh Python environment and run:

```bash
python -m pip install .
python -m demi_demo
```

The same demo is available as the `demi-demo` command after installation. To install a downloaded wheel, pass its local path to `python -m pip install`. The distribution is named `demi-inference` and the Python import is `demi`. Use an isolated environment because an unrelated PyPI distribution also provides an import named `demi`.

The demo generates synthetic pairwise counts in memory and prints two predictions:

| Positive cases | Branch | Score | Probability |
|---|---|---:|---:|
| 385 | Signed net count with clustered-Poisson probability | 2.000000 | 0.367062 |
| 386 | Direct effects with noisy-OR mediation | 2.069469 | 0.772575 |

These values are for the synthetic demo. Clinical use requires separate validation for the intended population, outcome, and setting.

## Use your own pairwise data

Each directed row describes a predictor and a target. For a target model, include the predictor-to-outcome rows and any relevant predictor-to-predictor rows. A present feature is `1`, a measured-absent feature is `0`, and an omitted feature is unknown.

| Column | Meaning |
|---|---|
| `target_concept_code_int`, `concept_code_int` | Integer IDs of the row's target and predictor, respectively |
| `n_code_target`, `n_code_no_target` | Predictor present with and without the target |
| `n_target_no_code`, `n_no_code_no_target` | Predictor absent with and without the target |
| `n_code`, `n_target`, `n_no_target` | Marginals consistent with the four cells in that row |
| `n_code_before_target`, `n_target_before_code` | Optional directed precedence counts among those with both concepts |
| `phi`, `total_effects`, `total_effects_log` | Optional stored edge statistics. The library computes missing statistics from counts. |

### Large targets (386 or more cases)

Supply precomputed temporal scores for the selected predictors, such as Bradley–Terry scores from a matching source population. The model uses those scores to order predictors and applies noisy-OR to estimate direct effects. The patient probability is the sigmoid of `prior_log_odds + score`.

```python
import pandas as pd
import demi

edges = pd.read_csv("pairwise_edges.csv")
order = pd.read_csv("temporal_scores.csv").set_index("concept_code_int")["temporal_order"]

model = demi.run_demi(
    edges,
    force_outcome=1000,
    outcome_prior_counts=(386, 900),  # replace with your paired target counts
    global_temporal_order=order,
    temporal_order_db_path="",  # use the supplied input directly
)
history = {1001: 1, 1002: 0}
print(model["predict_proba"](history))
print(model["predict_score"](history))
print(model["effect_df"])
```

When using an authorized SQLite database, pass its path as `temporal_order_db_path`. The default order table is `demi_temporal_order_optimized`. Supply explicit `outcome_prior_counts=(cases, noncases)` when modeling from a subset of edges or when predictor rows have different denominators.

### Small targets (385 cases or fewer)

Small targets use a signed count and need no temporal order. For an experimental clustered-Poisson probability, pass `small_sample_probability=True` and supply the directed predictor-pair rows with a `phi` column as `probability_pairwise_df`; see `demi_demo.py` for a complete example. A missing row in a supplied source contributes zero phi. The absence of a pairwise source is reported as unavailable when clustering requires it.

Check `probability_status` and `probability_failure_reason` before using a probability in an analysis. `predict_score` remains available for a signed-count model whose probability cannot be estimated.

## Tests and paper reproduction

```bash
python -m unittest discover -s tests -v
python examples/synthetic_example.py
```

The standalone tests exercise both sides of the v24 cutoff and missing-input behavior. The second command runs the paper's v17 synthetic example and checks the published probability of approximately 0.397.

| Path or tag | Purpose |
|---|---|
| `demi.py`, `demi_demo.py` | Standalone v24 algorithm and synthetic quick start |
| `CHANGELOG.md`, `CITATION.cff` | Version history and citation metadata |
| `paper/`, tag `v17` | Code and notes for reproducing the Journal of Biomedical Informatics article |
| Tag `v23` | Previous public algorithm and its examples |

The article evaluated v17. See [paper reproducibility notes](paper/REPRODUCIBILITY.md) for requirements and the results that can be reproduced with the files here.

> Alemi F, Lin Y, Elyazori H, Franzuela Cardenas V, Ramezani N, Lybarger K. Direct Effects Multiplicative Inference (DEMI): causal prediction from pairwise clinical relationships, applied to antidepressant response. *Journal of Biomedical Informatics*. 2026;105111. https://doi.org/10.1016/j.jbi.2026.105111

## Data access

The package includes synthetic examples only. The All of Us study knowledgebase, participant data, derived study tables, and SNOMED CT release files require separate authorization. For access requirements and the paper's rerun limitations, see [paper reproducibility notes](paper/REPRODUCIBILITY.md).

## License

The code is available for non-commercial use under the George Mason University Noncommercial Use License; the full text is in `LICENSE`, with the scope of what it covers stated at the top. It is a copyright license and does not grant patent or trademark rights. Commercial use requires a separate license from George Mason University: Office of Technology Transfer, ott@gmu.edu.

The license covers the code only. It does not cover All of Us data, the derived pairwise tables, SNOMED CT content, or any outputs saved in the notebook.

## Patent notice

The DEMI method is the subject of a pending U.S. patent application: "Medical Artificial General Intelligence (MAGI) System," U.S. Patent Application No. 19/253,342, published as US 2026/0066114 A1. Assignee: George Mason University.

## Funding

Patient-Centered Outcomes Research Institute (PCORI), award ME-2024C1-36732. The views expressed are those of the authors and do not necessarily represent the views of PCORI, its Board of Governors, or its Methodology Committee. We thank the participants of the All of Us Research Program and the NIH All of Us Research Program for access to the data used to construct the knowledgebase.

## Contact

Questions about the code or the article: Yili Lin (corresponding author), ylin26@gmu.edu, or open an issue in this repository.
