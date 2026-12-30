# Entropy of Spectral Mixtures on Hyperbolic Surfaces

The paper, with its verification code, reference metadata and vector figures:

**Entropy of spectral mixtures on hyperbolic surfaces**  
Yitzchak Shmalo (December 2026)

[Paper (PDF)](entropy-of-spectral-mixtures-hyperbolic-surfaces.pdf), [LaTeX source](entropy-of-spectral-mixtures-hyperbolic-surfaces.tex)

DOI: [10.5281/zenodo.25814563](https://doi.org/10.5281/zenodo.25814563)

## Main Result

Let $M$ be a closed connected Riemannian surface of constant curvature $-1$ with nonnegative Laplacian $\Delta_M$, $p = \sqrt{\Delta_M}$, unit cotangent bundle $X = S^*M$, and unit-speed geodesic flow $g_s$. For any fixed window radius $C \ge 0$, any density matrix $\rho_\lambda$ supported in $\operatorname{Ran}\mathbf{1}_{[\lambda-C,\lambda+C]}(p)$, and its logarithmic-time Schrödinger average $\bar{\rho}_\lambda$ over $[-H/2, H/2]$ ($H = \log\lambda$), if the averaged states have a semiclassical limit $\bar{\mu}$, then $\bar{\mu}$ is a $g_s$-invariant probability measure on $X$ and
$$\limsup_{\lambda\to\infty}\frac{S(\rho_\lambda)}{\log\lambda} = \limsup_{\lambda\to\infty}\frac{S(\bar\rho_\lambda)}{\log\lambda} \le h_{\bar\mu}(g_1), \qquad 0 \le S(\bar\rho_\lambda) - S(\rho_\lambda) \le \log(1+\log\lambda) + O_C(1),$$
with sharp constant $1$ (attained by the normalized full-window projection $\Pi_\lambda/\dim V_\lambda$ with limit Liouville measure $L$). Consequently, orthogonal projections $E_\lambda \subset V_\lambda$ of rank $r_\lambda$ whose time averages converge to $\bar\mu$ satisfy $r_\lambda \le \lambda^{h_{\bar\mu}(g_1)+o(1)}$.

## Repository Contents

- `code/verify_and_plot.py` — Standalone deterministic Python script verifying:
  1. Exact agreement between $64$-point Gauss–Legendre quadrature and the eigenbasis Schur-multiplier formula $(\mathcal{A}_R^B(\rho))_{ab} = \operatorname{sinc}(R(\mu_a - \mu_b)/2)\rho_{ab}$ (maximum Frobenius error $9.70\times 10^{-16}$).
  2. Exact attainment $S(\mathcal{A}_m^{B/m}(|v\rangle\langle v|)) = \log m$ for $m \in \{2,4,8,16,32,64,128,256\}$ (maximum error $2.66\times 10^{-15}$).
  3. Universal dephasing entropy-gain bound (Proposition 2.4, explicit constant $K_0 = \log 5 + e^{-1} + 4\sum_{k=2}^\infty k^{-2}\log k \approx 5.727510$) and Fourier-ensemble bound across $120$ uniform, GOE, and Poisson-spaced spectral instances ($0$ violations).
  4. Positive unital Gibbs variational inequality (Lemma 4.1) across $96$ noncommuting POVM instances ($0$ violations; exact projective-Gibbs saturation error $4.44\times 10^{-16}$).
  5. Thermodynamic pressure duality $\inf_s (\mathcal{P}(sa_k) - \bar\mu_\theta(sa_k)) \to \theta$ in a normalized $k=20$ two-shift periodic-orbit model (maximum discrepancy $9.9\times 10^{-4}$).
- `data/verification_summary.json` — Machine-readable deterministic verification output.
- `data/verified_refs_full.json` and `data/verified_extra_dois.json` — Live Crossref, OpenAlex, and arXiv verification logs for all cited literature and forward-citation priority checks.

Running `code/verify_and_plot.py` reproduces both vector figures (`fig1_dephasing_entropy_gain.pdf` and `fig2_pressure_duality_rank.pdf`) and `verification_summary.json` deterministically.

## Reproduction

```bash
python3 code/verify_and_plot.py ./out
```

Requires Python 3.10+, `numpy`, `scipy`, and `matplotlib`.

## Math Brain Program

This work is part of the Math Brain research program:
- Method description: <https://github.com/yspennstate/math-brain-public>
- Brain framework: <https://github.com/yspennstate/brain-framework-public>
- Program overview paper: <https://doi.org/10.5281/zenodo.24156239>
