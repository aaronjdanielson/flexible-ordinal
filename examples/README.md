# Examples

These scripts run from a source checkout after installing the package. They are
ordered from a first fit to a custom PyTorch training loop. Each runs in about a
minute or less on a laptop CPU, and CI runs all of them.

| Script | What it shows | Extra requirements |
| --- | --- | --- |
| [`train_demo.py`](train_demo.py) | Fitting with explicit validation rows, evaluating, saving and reloading a checkpoint, and writing the history and metrics | None |
| [`sklearn_pipeline.py`](sklearn_pipeline.py) | A scikit-learn pipeline with imputation and one-hot encoding, cross-validated RPS with `ordinal_scorer`, a grid search over heads and network widths, and expected ratings | scikit-learn |
| [`compare_heads.py`](compare_heads.py) | Every head fitted on one split of a public benchmark, with test scores, stop reasons, the head `select_head` chooses, and a reliability table | A download on first use; `--dataset simulated` runs offline |
| [`train_mixed.py`](train_mixed.py) | Numeric columns with learned categorical embeddings and feature gates, and predictions for an unseen category level | None |
| [`train_custom.py`](train_custom.py) | A custom PyTorch encoder trained through `OrdinalClassifier`, outcome draws, and reloading with `load(path, encoder=...)` | None |
| [`custom_loop.py`](custom_loop.py) | A probability head on a convolutional network in your own training loop, with early stopping, package metrics and saved weights | None |
| [`train_bayesian.py`](train_bayesian.py) | A Laplace approximation to the head's posterior, with posterior probability and posterior predictive draws | None |

Install the extra for the scikit-learn example with
`pip install "flexible-ordinal[benchmark]"`.
