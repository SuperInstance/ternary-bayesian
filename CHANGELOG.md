# Changelog

## 0.2.0

- Network marginals are exact (message passing on forests); the earlier blend of parent rows was wrong, and evidence now reaches ancestors.
- Several parents per node, cycles, missing CPT rows and impossible evidence are errors.
- NaN weights are refused; impossible updates return `None`; KL divergence is infinite where it should be.
- `VariationalInference` is documented as a mixture fitter; `fit` reports whether the target was reached.
- Naive Bayes keeps class priors as `Vec<f64>` and refuses bad rows, classes and feature counts.
- `propagate_round` is removed; several functions now return `Option` or `Result`.
