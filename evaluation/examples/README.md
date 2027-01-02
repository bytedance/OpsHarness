# Synthetic evaluation examples

The fixtures exercise the selection, audit, scoring, and statistics interfaces.
They use fictional incidents and are separate from the measured revision inputs
in [`results/revision/`](../../results/revision/).

| Files | Workflow |
|---|---|
| `selection_catalog.json`, `selection_history.json`, `selection_sources_*.json` | Shared query metadata and evolution sources |
| `testbed_queries.json` | Testbed T queries |
| `verification_bed_manifest_*.json` | Verification bed B membership across two evolution steps |
| `selection_novelty_test.json` | Seen/new failure family and template audit |
| `evaluation_truths.synthetic.jsonl`, `evaluation_predictions.synthetic.jsonl` | Five queries, four incidents, two systems, two methods, and three runs for scoring and paired statistics |

[`select_testbed.py`](../select_testbed.py) divides the shared synthetic catalog
into 24 historical queries and six testbed T queries using occurrence time.
[`select_verification_bed.py`](../select_verification_bed.py) separately selects
verification bed B from resolved history, with current sources and T excluded.
Use [audit_splits.py](../audit_splits.py) to check the resulting manifests.
[evaluate_predictions.py](../evaluate_predictions.py) scores the example
predictions and [analyze_runs.py](../analyze_runs.py) compares paired runs.
Each command accepts `--help`.

## Inspect changes within each system

Run the following from the repository root with a fresh output directory.

```bash
python evaluation/evaluate_predictions.py \
  --truths evaluation/examples/evaluation_truths.synthetic.jsonl \
  --predictions evaluation/examples/evaluation_predictions.synthetic.jsonl \
  --methods synthetic-full synthetic-baseline --runs 1 2 3 --out-dir /tmp/ops-example
python evaluation/analyze_runs.py --scores /tmp/ops-example/scores.jsonl \
  --method synthetic-full --baseline synthetic-baseline --system-breakdown \
  --output /tmp/ops-example/comparison.json
```

With `--system-breakdown`, each entry in `systems` includes `paired_metrics` for
each cutoff. The counts cover matched (query, run) pairs. A gain is a baseline
miss that the method gets right. A loss is the reverse. For example, the
synthetic `ss` system has zero net change at A@1, with two gains, two losses,
one shared hit and one shared miss.

`mean_difference_pp` is the within-system change in percentage points.
`without_system_pp` is the equally weighted mean change over the other systems
(null for a single system). It describes sensitivity to the system mix.
The confidence interval in `paired_comparison` still uses the full set of systems.
