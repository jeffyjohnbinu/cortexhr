# Model cards (Task 20)

One card per model, in the kit's template order (purpose and not-for, data, method, metrics, explanations, fairness, limits and risks, version and owner).
Numbers were re-run on 2026-11-20 by `python final_audit.py` (`reports/task20_final_evaluation.json`); `tests/test_final_audit.py` fails if a card and that file disagree.
These cards supersede `models/MODEL_CARD.md`, `models/attrition-v2/MODEL_CARD.md`, `models/payband-v1/MODEL_CARD.md` and `models/headcount-flow-v1/MODEL_CARD.md`, which are left as they were (the first is listed in `models/manifest.json` with a hash).

| Card | Model | Headline | Worst honest limit |
|---|---|---|---|
| `attendance-anomaly.md` | `iforest-rules-attendance-1.0` | precision 0.378, recall 0.600 | misses impossible hours and late spikes |
| `payroll-anomaly.md` | `iforest-rules-payroll-1.0` | rules only: precision 1.00, recall 0.78 | the model adds 3 finds and 149 false alarms |
| `chatbot-intent.md` | `tfidf-lr-intent-1.0` | 94.8% of the answers given are right | declines 42% of messages; templated English only |
| `resume-rank-v1.md` | `resume-rank-v1` | precision@5 0.94, twin gap 0.0 | generated data; only name and tier tested |
| `attrition-v2.md` | `attrition-v2` | ROC-AUC 0.716 (nested CV) | gain over logistic regression not demonstrated; gender score gap unexplained; monitor ALERT |
| `payband-v1.md` | `payband-v1` | typical error 5.3%, group gaps 0.02 points | does not repair past pay bias |
| `headcount-flow-v1.md` | `headcount-flow-v1` | company MAE 6.5 people | not best on the company total in the hold-out |

Owner field: replace `<your name>` in every card before you submit (`grep -l "<your name>" docs/model_cards/*.md` lists the ones left).
