# Model Card: [Your Project Title]

## Model Details
- **Selected Model:** Random Forest / Logistic Regression
- **Version:** 1.0
- **Task:** Binary classification - predict [target]
- **Training Data:** [source, n rows, date range]

## Intended Use
- **Primary use:** [e.g., identify customers at risk of churn for retention offers]
- **Out of scope:** [e.g., not for credit / hiring decisions]

## Metrics (Test Set, 20% holdout)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline | 0.00 | 0.00 | 0.00 | 0.00 | 0.50 |
| Logistic Regression |  |  |  |  |  |
| Random Forest |  |  |  |  |  |

**Selection rationale:** Chose [model] because F1 improved from [baseline] to [x],
with better recall, which matters more than precision because [cost of false negative].

## Limitations & Risks
- Data is imbalanced / from one period / one region
- Model may not generalize to [new segment]
- Features [X] could act as proxies for protected attributes

## Ethical Considerations
- False positives could cause [harm]
- Monitor performance by subgroup after deployment

## Reproducibility
- random_state=42, requirements.txt, run: python src/train_compare.py