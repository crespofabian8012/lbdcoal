# lbdcoal

Bayesian inference of the **Limit Birth-Death (LBD) coalescent** from diploid
single-cell DNA sequencing data of tumours. `lbdcoal` estimates the scaled
growth rate **Δ** and the time of origin **T** of a tumour under the LBD
coalescent of Crespo, Posada & Wiuf (2021), with the GT16 genotype model.

It contains the Python code of the benchmark described in the accompanying
preprint (see [Citation](#citation)).

## Methods

| Module | Method | Speed |
|---|---|---|
| `lbdcoal.inference.snyder` | Snyder filter on one CellPhy tree: 3D (Δ, T, θ) for clean data, 5D (+ allelic dropout and sequencing error) for data with errors | seconds per dataset |
| `lbdcoal.inference.smc2` | SMC² with a tempered pseudo-marginal sampler and an unbiased inner SMC | hours per dataset |
| `lbdcoal.inference.vipr_tf` | VIPR variational inference over ultrametric trees (TensorFlow) | hours per dataset |
| `lbdcoal.inference.beast_xml` | BEAST2 XML for the `lbdcoala` package (LBD tree prior, GT16 likelihood with the invariant sites appended) | — |
| `lbdcoal.inference.cellphy` | Wrapper for CellPhy (`raxml-ng-cellphy`) maximum-likelihood trees | — |

The BEAST2 package (Java) and the Stan models (run from R) are distributed
separately.

## Installation

```bash
git clone https://github.com/crespofabian8012/lbdcoal.git
cd lbdcoal
pip install -e .            # core: numpy, scipy
pip install -e ".[all]"     # + TensorFlow (VIPR), matplotlib (plots), pytest
```

CellPhy (`raxml-ng-cellphy`) is needed to build the trees used by the Snyder
filter; BEAST2 2.7 with the `lbdcoala` package is needed to run the XML files.

## Quick start

```python
from lbdcoal import run_snyder

# 3D filter on a CellPhy GT16JC+FE tree (clean data)
res = run_snyder("data.phy", tree_path="data.raxml.bestTree", m_theta=60)
print(res)              # posterior means and 95% HPD intervals of Δ, T, θ

# 5D filter for data with genotyping errors: use the OBSERVED invariant count
res = run_snyder("data.phy", tree_path="data.raxml.bestTree", n_inv=79,
                 m_theta=40, m_fADO=10, m_mSeqE=10)
```

Batch drivers run a method on every `.phy` file in a folder:

```bash
python -m lbdcoal.batch.cellphy --help   # CellPhy trees with ascertainment correction
python -m lbdcoal.batch.snyder  --help   # Snyder filters
python -m lbdcoal.batch.smc2    --help   # SMC²
python -m lbdcoal.batch.vipr    --help   # VIPR
python -m lbdcoal.batch.beast   --help   # BEAST2 XML generation and runs
```

## Input data

* PHYLIP alignments of unphased diploid genotypes in IUPAC codes
  (`A C G T` homozygous, `M R W S Y K` heterozygous, `N - ?` missing). A taxon
  named `healthycell` is used as the outgroup and removed before inference.
* Alignments usually contain variable sites only; give the number of invariant
  sites separately (`n_inv`). **For data with genotyping errors use the observed
  counts** (`nSobs`, `nInvobs` in the simulator's file names), never the true
  ones, which are unavailable for real data. The batch drivers do this
  automatically.
* Build CellPhy trees with **GT16JC+FE** and an ascertainment correction
  (`+ASC_LEWIS` on clean data, `+E+ASC_STAM{...}` with errors). With the default
  GT16+FO model the ultrametrised node heights are inflated with depth.

## Model conventions

* θ is the expected number of **genotype** changes per site per unit of model
  time; each allele mutates at rate θ/2 (the GTJC16 matrix is the product of two
  Jukes–Cantor alleles).
* LBD coalescent intensity Λ(t) = (2/κ) log[(a e^{Δt} + b)/(1 − e^{−Δ(T−t)})]
  with κ = 0.8; pairwise coalescent rate λ(t) = dΛ/dt = 2/h(t).
* Priors: Δ ~ Exponential(0.05); T | Δ from the LBD marginal,
  P(T ≤ t | Δ) = exp(−Δ/(e^{Δt} − 1)).

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests check the formulas numerically: the GTJC16 matrix is stochastic and
equals the product of two Jukes–Cantor alleles; λ(t) = dΛ/dt; the prior of T is
normalised and the sampler of T matches it; the inner SMC is unbiased against
exact quadrature; the VIPR tree density integrates to one; the Snyder filter
gives calibrated intervals on prior draws; and the BEAST2 XML contains the
invariant sites.

## Citation

If you use `lbdcoal`, please cite the preprint (DOI to be added) and

> Crespo FF, Posada D, Wiuf C (2021). Coalescent models derived from
> birth–death processes. *Theoretical Population Biology* 142:1–11.
> https://doi.org/10.1016/j.tpb.2021.09.003

## License

MIT — see [LICENSE](LICENSE).
