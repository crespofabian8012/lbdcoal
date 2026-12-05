# Changelog

## 0.3.1

* Repository links point to https://github.com/crespofabian8012/lbdcoal.

## 0.3.0

Rebuilt from the corrected scripts used for the benchmark.

* **Snyder filter**: replaced the earlier implementation with the corrected
  filter (Jacobian θ^−(n−1) of the time calibration, grid-cell volumes,
  corrected 5D error model). `SnyderResult` now reports the error-rate
  posteriors of the 5D filter.
* **SMC²**, **inner SMC** and **GT16 likelihood**: the exact GTJC16 matrix
  (the previous closed form was not a stochastic matrix), forest
  likelihood-ratio weights, an unbiased marginal-likelihood estimate and a
  correct evidence update.
* **VIPR**: corrected variational tree density (it integrates to one), IWAE
  gradient, Σ log C(k,2) term of the coalescent density.
* **Sampler of the time of origin**: exact inverse transform; the previous
  rejection sampler drew T about 25% too small.
* `log_lambda` returns log h(t); the log coalescent rate is `log_coal_rate`.
* **CellPhy**: the model is now a parameter (default GT16JC+FE+ASC_LEWIS);
  the previous wrapper hard-coded GT16+FO+E without ascertainment correction.
* **Batch drivers** use the observed counts nSobs / nInvobs for data with
  genotyping errors.
* Fixed imports: all modules import within the package and run with
  `python -m lbdcoal.<module>`.
* Removed modules not used in the benchmark: structured coalescent, PMCMC
  (parallel tempering and JAX), the old VIPR, CCARS, the old SMC kernels and
  the EMC sampler.
* Added numerical tests of the formulas.
