---
name: demi-v24
description: Run the local DEMI v24 synthetic demo or score a research history from authorized local pairwise counts. Use when asked to install, test, or use DEMI v24, interpret small- and large-target scores, or diagnose missing temporal scores and unavailable probabilities.
---

# Use DEMI v24

Use the Python package from this checkout or a v24 release wheel. Read [the v24 usage guide](../../../docs/v24-usage.md) for installation and the input examples. Verify the installed library in the chosen Python environment with:

```bash
python -I -c "import demi; print(demi.__version__)"
```

## Run the synthetic demo

Run `python -I -m demi_demo` in the same environment. Check that the 385-case target uses signed counts with a clustered-Poisson probability and the 386-case target uses direct effects. Compare the results with the demo table in the usage guide. Use `python examples/synthetic_example.py` from the repository root only for the paper's v17 reproduction check.

## Score local research inputs

1. Identify the outcome ID, paired case and noncase counts, directed edge table, and history of concept IDs. Use `1` for present, `0` for measured and absent, and omit unknowns. Keep research inputs in the authorized working environment.
2. For at most 385 cases, use the signed-count score. If probability is requested, enable `small_sample_probability` and pass directed predictor pairs with phi values as `probability_pairwise_df` when clustering needs them.
3. For at least 386 cases, supply precomputed temporal scores for the selected predictors through `global_temporal_order` or an authorized SQLite order table. If required scores are missing, report the missing input.
4. Report the DEMI version, branch, score, probability method, and probability status. For an unavailable estimate, report the reason from the model and the signed score if available. A finite zero probability is a valid result.
