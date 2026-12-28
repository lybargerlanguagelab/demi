"""Run both DEMI v24 branches on synthetic counts without a database."""

from math import sqrt

import pandas as pd

from demi import __version__, run_demi

OUTCOME = 1000
FEATURE_A = 1001
FEATURE_B = 1002
NONCASES = 900


def _edge(target, predictor, cells, code_first=0, target_first=0):
    a, b, c, d = cells
    return {
        "target_concept_code_int": target,
        "concept_code_int": predictor,
        "n_code_target": a,
        "n_code_no_target": b,
        "n_target_no_code": c,
        "n_no_code_no_target": d,
        "n_code": a + b,
        "n_target": a + c,
        "n_no_target": b + d,
        "n_code_before_target": code_first,
        "n_target_before_code": target_first,
        "phi": (a * d - b * c) / sqrt((a + b) * (c + d) * (a + c) * (b + d)),
    }


def synthetic_edges(cases):
    """Return internally consistent synthetic outcome and directed pair rows."""
    remaining = cases + NONCASES - 500
    return pd.DataFrame([
        _edge(OUTCOME, FEATURE_A, (200, 280, cases - 200, 620)),
        _edge(OUTCOME, FEATURE_B, (100, 85, cases - 100, 815)),
        _edge(FEATURE_B, FEATURE_A, (165, 315, 20, remaining), 140, 25),
        _edge(FEATURE_A, FEATURE_B, (165, 20, 315, remaining), 25, 140),
    ])


def fit_synthetic_model(cases, *, global_temporal_order=None):
    """Fit a synthetic model with explicit input counts and optional stored order."""
    edges = synthetic_edges(cases)
    return run_demi(
        edges,
        force_outcome=OUTCOME,
        outcome_prior_counts=(cases, NONCASES),
        global_temporal_order=global_temporal_order,
        temporal_order_db_path="",
        small_sample_probability=True,
        probability_pairwise_df=edges.loc[edges["target_concept_code_int"] != OUTCOME],
        net_count_all_targets=False,
    )


def main():
    print(f"DEMI {__version__} | synthetic data")
    patient = {FEATURE_A: 1, FEATURE_B: 1}
    for cases, order in [(385, None), (386, {FEATURE_A: 0.75, FEATURE_B: 0.25})]:
        model = fit_synthetic_model(cases, global_temporal_order=order)
        prediction = model["predict_proba"](patient)
        score = model["predict_score"](patient)
        print(
            f"{cases} cases | {model['sample_type']} | {model['probability_method']} | "
            f"predictors={len(model['score_predictors'])} | score={score:.6f} | "
            f"probability={prediction:.6f}"
        )


if __name__ == "__main__":
    main()
