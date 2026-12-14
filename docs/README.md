# flexible-ordinal documentation

[← Project README](../README.md)

| Page | Contents |
| --- | --- |
| [User guide](user-guide.md) | The `OrdinalClassifier` estimator and the `fit()` function, scikit-learn pipelines and scoring, [the feature network: depth, normalization, dropout, residual connections, gates, and embeddings](user-guide.md#configuring-the-feature-network), input requirements, choosing a head, sample weights, optimizers, prediction, [posterior predictive draws](user-guide.md#bayesian-heads-and-posterior-prediction), linear-model coefficients, saving and loading, [custom PyTorch encoders](user-guide.md#using-a-custom-pytorch-encoder) and training loops |
| [Models and training objectives](models.md) | The eight probability heads, the three losses, [Bayesian heads](models.md#bayesian-heads), identification, and relation to published methods |
| [Evaluation and calibration](evaluation.md) | Predictive scores, scoring saved predictions, and reliability tables |
| [Benchmark datasets](datasets.md) | Downloading and verifying the seven benchmarks, and stratified splitting |
| [Benchmarks and baselines](benchmarks.md) | Comparing heads, the comparison runner, category-order controls, an orientation run of every neural head, and gradient-boosting baselines |

## Technical reports

| Report | PDF | Source |
| --- | --- | --- |
| Methods note: probability models, objectives, identification, numerical evaluation, and references | [ordinal_methods.pdf](https://github.com/aaronjdanielson/flexible-ordinal/releases/latest/download/ordinal_methods.pdf) | [ordinal_methods.tex](ordinal_methods.tex) |
| Results report: experimental protocol, benchmark measurements, and limits on their interpretation. Historical: covers proportional odds, cumulative, continuation, and softmax, and predates the adjacent, log-concave, s-concave, and interlacing heads; see the [orientation run](benchmarks.md#orientation-run-of-the-neural-heads) for those | [ordinal_results.pdf](https://github.com/aaronjdanielson/flexible-ordinal/releases/latest/download/ordinal_results.pdf) | [ordinal_results.tex](ordinal_results.tex) |

The PDFs are attached to each GitHub release. To build them locally from the
repository root (requires a LaTeX installation; no `.bib` files or images are
needed):

```bash
mkdir -p output/pdf
for doc in ordinal_methods ordinal_results; do
  pdflatex -halt-on-error -interaction=nonstopmode -output-directory=output/pdf "docs/$doc.tex"
  pdflatex -halt-on-error -interaction=nonstopmode -output-directory=output/pdf "docs/$doc.tex"
done
```
