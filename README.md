# Trust-Region Quantum-Newton Nested Optimization Model (TR-QN-NOM)

Official implementation and LaTeX manuscript for **TR-QN-NOM: Trust-Region Quantum-Newton Nested Optimization for Barren-Plateau-Resilient Parameterized Quantum Circuit Learning**.

## Repository Contents

- `tr_qn_nom.py` — Standalone single-cell Python/Colab implementation of TR-QN-NOM (Riemannian Quantum Newton with fidelity trust region, hybrid BFGS + Fubini-Study QNG, depth-aware odd-$Y$ commutator pool, basin hand-off, cached saddle-escape probe, and zero-depth parameter kicks) across all five benchmarks (4-qubit Max-Cut, $p=2$ quartic polynomial, 4-qubit spin Hamiltonian, and global $Z^{\otimes 4}$ / $Z^{\otimes 6}$ observables).
- `paper/` — Springer Nature (`sn-jnl`) LaTeX manuscript source (`sn-article.tex`, `sn-bibliography.bib`, `sn-vancouver-num.bst`, and figures).
- `requirements.txt` — Python dependencies.

## Quick Start

```bash
pip install -r requirements.txt
python tr_qn_nom.py
```
