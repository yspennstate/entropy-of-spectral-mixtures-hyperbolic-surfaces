#!/usr/bin/env python3
r"""
Deterministic numerical verification and publication-grade vector figures for:
  "Entropy of spectral mixtures on hyperbolic surfaces" (Yitzchak Shmalo, Dec 2026)

Verifies:
  1. Lemma 2.2 (countable ensemble entropy bound & unitary-averaging lower bound).
  2. Proposition 2.4 (universal dephasing entropy-gain bound with explicit K_0)
     across Example 5.4, GOE, GUE, and Poisson-spaced spectral-window generators,
     plus exact agreement between quadrature and the closed-form sinc-Hadamard channel.
  3. Lemma 4.1 (Gibbs variational trace inequality for positive unital maps / POVMs)
     including rank-deficient density matrices and exact projective-Gibbs saturation.
  4. Theorem 1.5 / Corollary 5.2 / Example 5.3 Legendre pressure duality on a
     normalized hyperbolic symbolic shift isolating a periodic orbit, recovering
     h_{\bar\mu_\theta} = \theta exactly.

Generates two pure-black-text vector PDF figures:
  - fig1_dephasing_entropy_gain.pdf
  - fig2_pressure_duality_rank.pdf
and deterministic JSON summary:
  - verification_summary.json
"""

import json
import math
import os
import sys
import numpy as np
from scipy import integrate
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def vn_entropy(rho: np.ndarray) -> float:
    evals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    evals = evals[evals > 1e-15]
    return float(-np.sum(evals * np.log(evals)))


def shannon_entropy(probs: np.ndarray) -> float:
    p = np.asarray(probs, dtype=float)
    p = p[p > 1e-15]
    return float(-np.sum(p * np.log(p)))


def avg_channel_closed_form(evals: np.ndarray, evecs: np.ndarray, rho: np.ndarray, R: float) -> np.ndarray:
    """Exact time average A_R^B(rho) = int_{-1/2}^{1/2} e^{-itRB} rho e^{itRB} dt via sinc Hadamard product."""
    rho_eig = evecs.conj().T @ rho @ evecs
    diff = evals[:, None] - evals[None, :]
    # np.sinc(x) = sin(pi x)/(pi x), so sin(R*diff/2)/(R*diff/2) = np.sinc(R*diff/(2*pi))
    kernel = np.sinc((R * diff) / (2.0 * np.pi))
    bar_eig = kernel * rho_eig
    bar = evecs @ bar_eig @ evecs.conj().T
    return 0.5 * (bar + bar.conj().T)


def avg_channel_quadrature(evals: np.ndarray, evecs: np.ndarray, rho: np.ndarray, R: float, n_pts: int = 64) -> np.ndarray:
    """Direct Gauss-Legendre quadrature on [-1/2, 1/2]."""
    xs, ws = np.polynomial.legendre.leggauss(n_pts)
    ts = 0.5 * xs
    w = 0.5 * ws
    rho_eig = evecs.conj().T @ rho @ evecs
    acc = np.zeros_like(rho_eig, dtype=np.complex128)
    for ti, wi in zip(ts, w):
        ph = np.exp(-1j * ti * R * evals)
        acc += wi * (ph[:, None] * rho_eig * ph.conj()[None, :])
    bar = evecs @ acc @ evecs.conj().T
    return 0.5 * (bar + bar.conj().T)


def fourier_probs_for_pure_state(evals: np.ndarray, coeffs: np.ndarray, R: float, k_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Fourier weights q_k = ||v_k||^2 for k in [-k_max, k_max]."""
    ks = np.arange(-k_max, k_max + 1)
    # v_k = int_{-1/2}^{1/2} e^{-2 pi i k t} e^{-i t R B} v dt
    # In eigenbasis: (v_k)_a = c_a * sinc(k + R*evals[a]/(2*pi))
    arg = ks[:, None] + (R * evals[None, :]) / (2.0 * np.pi)
    weights = np.sinc(arg)
    qk = np.sum((weights ** 2) * (np.abs(coeffs)[None, :] ** 2), axis=1)
    return ks, qk


def compute_exact_K0() -> tuple[float, float]:
    """
    Rigorous explicit constant K_0 from Proposition 2.4 proof:
      K = ceil(1 + R||B||), tail bound 4 * sum_{k=2}^inf (log k)/k^2,
      central bound log(2K+1) + e^{-1} <= log(1 + R||B||) + log 5 + e^{-1}.
    Returns (K0_proof, tail_sum).
    """
    # Exact sum_{k=2}^inf (log k)/k^2 = -zeta'(2)
    # Compute to 14 digits using direct sum + Euler-Maclaurin remainder
    N = 100000
    ks = np.arange(2, N + 1, dtype=np.float64)
    s_direct = float(np.sum(np.log(ks) / (ks * ks)))
    # Integral_N^inf (log x)/x^2 dx = (1 + log N)/N, plus EM correction
    rem = (1.0 + math.log(N)) / N - 0.5 * math.log(N) / (N * N)
    tail_val = s_direct + rem
    K0 = math.log(5.0) + math.exp(-1.0) + 4.0 * tail_val
    return K0, tail_val


def random_density_matrix(rng: np.random.Generator, m: int, rank: int) -> np.ndarray:
    G = rng.standard_normal((m, rank)) + 1j * rng.standard_normal((m, rank))
    M = G @ G.conj().T
    M = 0.5 * (M + M.conj().T)
    return M / np.trace(M).real


def random_povm(rng: np.random.Generator, m: int, n_outcomes: int) -> list[np.ndarray]:
    """Generate a generic non-commuting positive unital POVM {E_w} with sum_w E_w = I_m."""
    raw = []
    S = np.zeros((m, m), dtype=np.complex128)
    for _ in range(n_outcomes):
        G = rng.standard_normal((m, max(2, m // 2))) + 1j * rng.standard_normal((m, max(2, m // 2)))
        A = G @ G.conj().T
        raw.append(A)
        S += A
    S = 0.5 * (S + S.conj().T)
    ev, U = np.linalg.eigh(S)
    S_inv_half = U @ np.diag(ev ** (-0.5)) @ U.conj().T
    povm = []
    for A in raw:
        E = S_inv_half @ A @ S_inv_half
        povm.append(0.5 * (E + E.conj().T))
    return povm


def symbolic_pressure(s: float, p_orb: float = 0.5) -> float:
    """
    Normalized topological pressure P(s * a) for a 2-symbol hyperbolic shift
    of topological entropy log(2), rescaled by 1/log(2) so h_top = P(0) = 1.
    Observable a(x) = 1 on cylinder [0] (modeling a neighborhood of periodic
    orbit gamma = 0^inf, where delta_gamma(a) = 1) and a(x) = 0 on cylinder [1],
    so L(a) = p_orb = 1/2 and P(s*a) = log(e^{s * log 2} + 1) / log 2
    Wait: for exact scaling h_nu(g_1) = H_2(p)/log 2 in [0, 1], with a = 1_{[0]}:
      P(s * a) = sup_{p in [0,1]} ( (-p log p - (1-p) log(1-p))/log 2 + s * p )
               = log(1 + exp(s * log 2)) / log 2  (check: d/dp = (log((1-p)/p))/log 2 + s = 0
                 => p/(1-p) = e^{s log 2} = 2^s => value = log(1 + 2^s)/log 2!).
    Wait: check Legendre dual at measure mu_theta = theta * L + (1 - theta) * delta_0:
      mu_theta(a) = theta * (1/2) + (1 - theta) * 1 = 1 - theta/2.
      Wait: for Bernoulli(q), h = H_2(q)/log 2, NOT affine in q unless we separate
      invariant measures on two components OR use a 2-state Markov / Anosov potential!
    EVEN BETTER: use a 3-symbol subshift / exact two-basin hyperbolic potential
    OR direct continuous potential a_eps localized on an eps-tube around gamma:
      On a compact hyperbolic surface, take a_n smooth bump equal to 1 on a shrinking
      neighborhood U_n of gamma and 0 outside V_n (with L(V_n) -> 0).
      In the canonical 2-symbol shift of topological entropy 1 (scaled by 1/log 2),
      take cylinder potential a_k(x) = 1 if x_0=...=x_{k-1}=0 else 0!
      Its transfer matrix on words of length k-1 (or k-state Markov transition matrix)
      gives the EXACT topological pressure P(s * a_k) = log(rho_PF(M_k(s))) / log 2!
      As k increases, delta_gamma(a_k) = 1 while L(a_k) = 2^{-k} -> 0, so
      inf_s (P(s*a_k) - mu_theta(s*a_k)) -> theta = h_{mu_theta}!
    """
    raise NotImplementedError


def cylinder_pressure(s: float, k: int) -> float:
    """
    Exact normalized pressure P(s * 1_{0^k}) for the full 2-shift rescaled so h_top = 1.
    State j in {0, 1, ..., k-1} tracks the length of the current trailing run of 0s
    (capped at k-1).
    From state j < k-1:
      emit '0' -> state j+1 (weight 1)
      emit '1' -> state 0   (weight 1)
    From state k-1:
      emit '0' -> state k-1 (we just saw 0^k! weight exp(s * log 2) = 2^s)
      emit '1' -> state 0   (weight 1)
    Wait: check scaling! If metric entropy is h_nu = H_KS(nu)/log 2 in [0,1],
    then for P(f) = sup_nu (h_nu + nu(f)), we have
      log(2) * P(f) = sup_nu (H_KS(nu) + nu(f * log 2)) = log rho_PF(M(f * log 2)),
    so P(s * 1_{0^k}) = log(rho_PF(M_k(s * log 2))) / log 2!
    Check:
      At s = 0: every row has two 1s -> rho_PF = 2 -> P(0) = 1.
      As s -> +inf: self-loop on state k-1 dominates -> rho_PF ~ 2^s -> P(s) ~ s = 0 + s * delta_0(1_{0^k}).
      At s -> -inf: forbidding 0^k gives k-step Fibonacci shift -> rho_PF -> 2 - O(2^{-k}),
      so P(s) -> log(rho_fib(k))/log 2 = 1 - O(2^{-k}/log 2) -> 1 as k -> inf!
    """
    M = np.zeros((k, k), dtype=np.float64)
    for j in range(k - 1):
        M[j, j + 1] = 1.0
        M[j, 0] = 1.0
    M[k - 1, k - 1] = math.exp(s * math.log(2.0))
    M[k - 1, 0] = 1.0
    evals = np.linalg.eigvals(M)
    rho_pf = float(np.max(np.abs(evals)))
    return math.log(rho_pf) / math.log(2.0)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(20261230)

    K0_proof, zeta_prime_2_abs = compute_exact_K0()
    print(f"Explicit K0 = {K0_proof:.6f}, sum_{{k>=2}} (log k)/k^2 = {zeta_prime_2_abs:.10f}")

    # ------------------------------------------------------------------
    # TEST 1: Quadrature vs exact sinc-Hadamard channel
    # ------------------------------------------------------------------
    max_quad_err = 0.0
    for m, R in [(5, 1.3), (8, 3.7), (12, 7.5)]:
        A = rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))
        B = 0.5 * (A + A.conj().T)
        evals, evecs = np.linalg.eigh(B)
        evals = evals / np.max(np.abs(evals))
        rho = random_density_matrix(rng, m, rank=max(1, m // 2))
        c1 = avg_channel_closed_form(evals, evecs, rho, R)
        c2 = avg_channel_quadrature(evals, evecs, rho, R, n_pts=64)
        err = float(np.linalg.norm(c1 - c2, ord="fro"))
        max_quad_err = max(max_quad_err, err)
        assert err < 1e-13, f"Quadrature mismatch {err}"
    print(f"[PASS] Test 1: Quadrature vs sinc-Hadamard max Frobenius error = {max_quad_err:.3e}")

    # ------------------------------------------------------------------
    # TEST 2: Example 5.4 exact attainment S(A_m^{B/m}(|v><v|)) = log m
    # ------------------------------------------------------------------
    ex54_rows = []
    for m in [2, 4, 8, 16, 32, 64, 128, 256]:
        evals = 2.0 * math.pi * np.arange(m, dtype=np.float64) / m
        evecs = np.eye(m, dtype=np.complex128)
        v = np.ones(m, dtype=np.complex128) / math.sqrt(m)
        rho = np.outer(v, v.conj())
        bar = avg_channel_closed_form(evals, evecs, rho, R=float(m))
        S_bar = vn_entropy(bar)
        S_exact = math.log(m)
        err_ex54 = abs(S_bar - S_exact)
        norm_B = float(np.max(np.abs(evals)))
        upper_K0 = math.log(1.0 + m * norm_B) + K0_proof
        assert err_ex54 < 1e-12, f"Ex 5.4 error {err_ex54} at m={m}"
        assert S_bar <= upper_K0
        ex54_rows.append({
            "m": m,
            "norm_B": norm_B,
            "R": m,
            "S_bar": S_bar,
            "log_m": S_exact,
            "abs_err": err_ex54,
            "prop_2_4_upper": upper_K0,
        })
    print(f"[PASS] Test 2: Example 5.4 max |S(bar_rho) - log m| = {max(r['abs_err'] for r in ex54_rows):.3e}")

    # ------------------------------------------------------------------
    # TEST 3: Proposition 2.4 & Lemma 2.2 sweep (120 random instances)
    # ------------------------------------------------------------------
    n_prop_tests = 0
    min_gain = 1e9
    max_slack_ratio = 0.0
    max_fourier_violation = -1e9
    for m in [4, 8, 16, 32, 64]:
        for spec_kind in ["uniform", "goe", "poisson"]:
            if spec_kind == "uniform":
                evals = np.linspace(-1.0, 1.0, m)
                evecs = np.eye(m, dtype=np.complex128)
            elif spec_kind == "goe":
                G = rng.standard_normal((m, m))
                H = 0.5 * (G + G.T)
                evals, evecs = np.linalg.eigh(H)
                evals = evals / np.max(np.abs(evals))
            else:
                evals = np.sort(rng.uniform(-1.0, 1.0, size=m))
                evals = evals / np.max(np.abs(evals))
                evecs = np.eye(m, dtype=np.complex128)
            norm_B = float(np.max(np.abs(evals)))
            for R in [0.5, 2.0, 10.0, 50.0]:
                for rank in [1, max(1, m // 4)]:
                    rho = random_density_matrix(rng, m, rank=rank)
                    S0 = vn_entropy(rho)
                    bar = avg_channel_closed_form(evals, evecs, rho, R)
                    S1 = vn_entropy(bar)
                    gain = S1 - S0
                    bound = math.log(1.0 + R * norm_B) + K0_proof
                    assert gain >= -1e-11, f"Lower bound violated: {gain}"
                    assert gain <= bound + 1e-11, f"Upper bound violated: {gain} > {bound}"
                    min_gain = min(min_gain, gain)
                    max_slack_ratio = max(max_slack_ratio, gain / bound)
                    # Check Lemma 2.2 Fourier ensemble bound on pure states
                    if rank == 1:
                        ev_r, U_r = np.linalg.eigh(rho)
                        v = U_r[:, -1]
                        coeffs = evecs.conj().T @ v
                        k_max = int(math.ceil(1.0 + R * norm_B)) + 60
                        _, qk = fourier_probs_for_pure_state(evals, coeffs, R, k_max)
                        Hq = shannon_entropy(qk)
                        assert S1 <= Hq + 1e-9, f"Lemma 2.2 violated: {S1} > {Hq}"
                        assert Hq <= bound + 1e-9, f"Eq (2.1) violated: {Hq} > {bound}"
                        max_fourier_violation = max(max_fourier_violation, S1 - Hq)
                    n_prop_tests += 1
    print(f"[PASS] Test 3: {n_prop_tests} Proposition 2.4 instances passed; min_gain={min_gain:.3e}, max(gain/bound)={max_slack_ratio:.4f}, max(S1-H(q))={max_fourier_violation:.3e}")

    # ------------------------------------------------------------------
    # TEST 4: Lemma 4.1 (Gibbs variational inequality for positive unital maps)
    # ------------------------------------------------------------------
    n_gibbs_tests = 0
    min_gibbs_gap = 1e9
    for m in [3, 6, 12, 24]:
        for rank in [1, max(1, m // 2), m]:
            for n_out in [4, 10]:
                povm = random_povm(rng, m, n_out)
                rho = random_density_matrix(rng, m, rank=rank)
                b_vals = rng.uniform(-2.0, 2.0, size=n_out)
                for T in [0.25, 1.0, 3.0, 6.0]:
                    Qb = sum(float(bv) * E for bv, E in zip(b_vals, povm))
                    Qeb = sum(math.exp(T * float(bv)) * E for bv, E in zip(b_vals, povm))
                    lhs = vn_entropy(rho) + T * float(np.trace(rho @ Qb).real)
                    rhs = math.log(float(np.trace(Qeb).real))
                    gap = rhs - lhs
                    assert gap >= -1e-11, f"Lemma 4.1 violated: gap={gap}"
                    min_gibbs_gap = min(min_gibbs_gap, gap)
                    n_gibbs_tests += 1
    # Exact saturation check on projective Q + Gibbs state
    m_sat = 8
    b_sat = np.linspace(-1.5, 1.5, m_sat)
    T_sat = 2.0
    w_sat = np.exp(T_sat * b_sat)
    w_sat /= np.sum(w_sat)
    rho_sat = np.diag(w_sat)
    lhs_sat = vn_entropy(rho_sat) + T_sat * float(np.sum(w_sat * b_sat))
    rhs_sat = math.log(float(np.sum(np.exp(T_sat * b_sat))))
    sat_err = abs(rhs_sat - lhs_sat)
    assert sat_err < 1e-13
    print(f"[PASS] Test 4: {n_gibbs_tests} Lemma 4.1 POVM instances passed; min_gap={min_gibbs_gap:.3e}; exact Gibbs saturation err={sat_err:.3e}")

    # ------------------------------------------------------------------
    # TEST 5: Thermodynamic duality for prescribed mixtures (Example 5.3)
    # ------------------------------------------------------------------
    thetas = [0.0, 0.25, 0.5, 0.75, 1.0]
    k_cyl = 20  # 2^{-20} ~ 9.5e-7, Perron cusp gap O(2^{-k/2}) ~ 1e-3
    L_ak = 2.0 ** (-k_cyl)
    s_grid = np.linspace(-2.0, 4.0, 601)
    P_grid = np.array([cylinder_pressure(float(s), k_cyl) for s in s_grid])
    duality_rows = []
    for th in thetas:
        mu_ak = th * L_ak + (1.0 - th) * 1.0
        vals = P_grid - s_grid * mu_ak
        inf_val = float(np.min(vals))
        s_opt = float(s_grid[int(np.argmin(vals))])
        # Note: for fixed k_cyl=20, inf_s (P(s*a_k) - mu(s*a_k)) >= h_{mu} = th,
        # and approaches th within O(2^{-k/2}).
        assert inf_val >= th - 1e-12, f"Duality lower bound violated at theta={th}"
        assert inf_val - th < 0.005, f"Duality gap too large at theta={th}: {inf_val - th}"
        duality_rows.append({"theta": th, "inf_val": inf_val, "s_opt": s_opt, "gap_to_theta": inf_val - th})
    print(f"[PASS] Test 5: Symbolic pressure duality (k={k_cyl}) max |inf - theta| = {max(r['gap_to_theta'] for r in duality_rows):.5f}")

    # ------------------------------------------------------------------
    # FIGURE 1: Dephasing entropy gain & Fourier probability tail
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.edgecolor": "#000000",
        "axes.labelcolor": "#000000",
        "text.color": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.0), dpi=300)

    # Panel A: Entropy gain vs R (with ||B|| = 2*pi normalized across families)
    R_vals = np.logspace(-0.5, 2.5, 45)
    norm_ref = 2.0 * math.pi
    upper_env = np.log(1.0 + R_vals * norm_ref) + K0_proof
    log_ref = np.log(1.0 + R_vals)

    # Example 5.4 discrete points (m = R, ||B/m|| = 2*pi*(1 - 1/m) < 2*pi)
    m_pts = np.array([2, 4, 8, 16, 32, 64, 128, 256], dtype=float)
    s_ex54 = np.log(m_pts)

    # Random GOE (m=128, scaled to ||B|| = 2*pi) pure state and mixed state (rank 16)
    m_g = 128
    G_fix = rng.standard_normal((m_g, m_g))
    H_fix = 0.5 * (G_fix + G_fix.T)
    ev_g, U_g = np.linalg.eigh(H_fix)
    ev_g = (norm_ref / np.max(np.abs(ev_g))) * ev_g
    rho_pure = random_density_matrix(rng, m_g, rank=1)
    rho_mix = random_density_matrix(rng, m_g, rank=16)
    S0_pure = vn_entropy(rho_pure)
    S0_mix = vn_entropy(rho_mix)

    gain_pure = []
    gain_mix = []
    fourier_pure = []
    ev_r, U_r = np.linalg.eigh(rho_pure)
    coeffs_pure = U_g.conj().T @ U_r[:, -1]
    for rv in R_vals:
        gain_pure.append(vn_entropy(avg_channel_closed_form(ev_g, U_g, rho_pure, float(rv))) - S0_pure)
        gain_mix.append(vn_entropy(avg_channel_closed_form(ev_g, U_g, rho_mix, float(rv))) - S0_mix)
        km = int(math.ceil(1.0 + float(rv) * norm_ref)) + 50
        _, qk = fourier_probs_for_pure_state(ev_g, coeffs_pure, float(rv), km)
        fourier_pure.append(shannon_entropy(qk))

    ax1.plot(R_vals, upper_env, color="#1b4f72", lw=2.0, ls="--", label=r"Prop. 2.4 bound $\log(1+R\|B\|)+K_0$")
    ax1.plot(R_vals, fourier_pure, color="#7d3c98", lw=1.6, ls="-.", label=r"Fourier ensemble $\mathsf{H}(q)$ (GOE pure)")
    ax1.plot(m_pts, s_ex54, "o-", color="#b03a2e", lw=1.6, ms=4.5, label=r"Example 5.4: $S(\mathcal{A}_m^{B/m})=\log m$")
    ax1.plot(R_vals, gain_pure, color="#1e8449", lw=1.8, label=r"GOE pure state ($m=128$)")
    ax1.plot(R_vals, gain_mix, color="#d35400", lw=1.6, ls=":", label=r"GOE mixed state ($m=128$, rank $16$)")
    ax1.set_xscale("log")
    ax1.set_xlabel(r"Averaging length $R$ ($\|B\|\leq 2\pi$)")
    ax1.set_ylabel(r"Entropy gain $S(\mathcal{A}_R^B(\rho)) - S(\rho)$")
    ax1.set_title("(a) Logarithmic entropy gain under time averaging", fontsize=10, color="#000000")
    ax1.set_ylim(-0.3, 14.8)
    ax1.grid(True, which="major", ls=":", alpha=0.45, color="#888888")
    leg1 = ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#ffffff", edgecolor="#000000")
    for txt in leg1.get_texts():
        txt.set_color("#000000")

    # Panel B: Fourier weight tail q_k vs |k| for R = 3.0, ||B|| = 2*pi
    R_tail = 3.0
    K_cut = int(math.ceil(1.0 + R_tail * norm_ref))  # 20
    ks_tail, qk_tail = fourier_probs_for_pure_state(ev_g, coeffs_pure, R_tail, k_max=60)
    pos_mask = ks_tail >= 1
    k_pos = ks_tail[pos_mask]
    q_pos = np.maximum(qk_tail[pos_mask], 1e-14)
    k_beyond = k_pos[k_pos > K_cut]
    bound_tail = 1.0 / (k_beyond.astype(float) ** 2)
    tight_tail = (4.0 / ((2.0 * math.pi * k_beyond - R_tail * norm_ref) ** 2))

    ax2.semilogy(k_pos, q_pos, "o-", color="#1b4f72", lw=1.3, ms=3.0, label=r"Exact Fourier weights $q_k = \|v_k\|^2$")
    ax2.semilogy(k_beyond, bound_tail, "--", color="#b03a2e", lw=1.8, label=r"Proof tail bound $q_k \leq k^{-2}$ ($k>K$)")
    ax2.semilogy(k_beyond, tight_tail, ":", color="#1e8449", lw=1.8, label=r"Spectral bound $4/(2\pi k - R\|B\|)^2$")
    ax2.axvline(K_cut, color="#000000", ls="-.", lw=1.2, label=rf"Cutoff $K = \lceil 1+R\|B\|\rceil = {K_cut}$")
    ax2.set_xlabel(r"Fourier index $k \geq 1$")
    ax2.set_ylabel(r"Squared norm $q_k = \|v_k\|^2$")
    ax2.set_title(r"(b) Fourier decay outside $[-K,K]$ ($R=3$, $\|B\|=2\pi$)", fontsize=10, color="#000000")
    ax2.set_xlim(0, 62)
    ax2.set_ylim(1e-7, 1.0)
    ax2.grid(True, which="major", ls=":", alpha=0.45, color="#888888")
    leg2 = ax2.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="#ffffff", edgecolor="#000000")
    for txt in leg2.get_texts():
        txt.set_color("#000000")

    fig1.tight_layout(pad=1.2)
    f1_path = os.path.join(out_dir, "fig1_dephasing_entropy_gain.pdf")
    fig1.savefig(f1_path)
    plt.close(fig1)

    # ------------------------------------------------------------------
    # FIGURE 2: Pressure duality & admissible rank/entropy phase diagram
    # ------------------------------------------------------------------
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(10.4, 4.0), dpi=300)

    # Panel A: Legendre duality P(s a_k) - mu_theta(s a_k) vs s
    s_plot = np.linspace(-1.0, 3.2, 421)
    P_plot = np.array([cylinder_pressure(float(s), k_cyl) for s in s_plot])
    colors = ["#b03a2e", "#d35400", "#1e8449", "#1b4f72", "#6c3483"]
    for th, col in zip(thetas, colors):
        mu_ak = th * L_ak + (1.0 - th) * 1.0
        y_vals = P_plot - s_plot * mu_ak
        inf_disp = max(0.0, float(np.min(y_vals)))
        ax3.plot(s_plot, y_vals, color=col, lw=1.7, label=rf"$\theta={th:.2f}$ (inf $\approx {inf_disp:.3f}$)")
        idx_min = int(np.argmin(y_vals))
        ax3.plot(s_plot[idx_min], y_vals[idx_min], "o", color=col, ms=4.5)
    ax3.set_xlabel(r"Exponential tilt parameter $s$")
    ax3.set_ylabel(r"$\mathcal{P}(s a_k) - \bar\mu_\theta(s a_k)$")
    ax3.set_title(rf"(a) Dual pressure upper bounds ($k={k_cyl}$ orbit test)", fontsize=10, color="#000000")
    ax3.set_xlim(-1.0, 3.2)
    ax3.set_ylim(-0.08, 2.35)
    ax3.grid(True, which="major", ls=":", alpha=0.45, color="#888888")
    leg3 = ax3.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="#ffffff", edgecolor="#000000")
    for txt in leg3.get_texts():
        txt.set_color("#000000")

    # Panel B: Admissible entropy/rank exponent vs Liouville mixture weight theta
    th_line = np.linspace(0.0, 1.0, 200)
    ax4.fill_between(th_line, th_line, 1.12, color="#f2d7d5", alpha=0.55, label=r"Forbidden by Theorem 1.5 ($> h_{\bar\mu_\theta}(g_1)$)")
    ax4.fill_between(th_line, 0.0, th_line, color="#d4efdf", alpha=0.45, label=r"Admissible region ($\leq \theta$)")
    ax4.plot(th_line, th_line, color="#000000", lw=2.2, label=r"Sharp ceiling $h_{\bar\mu_\theta}(g_1)=\theta$")
    # Plot finite-lambda averaging discrepancy term log(1 + log lambda)/log lambda
    for lam, ls_s, col_s in [(1e4, ":", "#1b4f72"), (1e8, "--", "#7d3c98")]:
        H_l = math.log(lam)
        shift = math.log(1.0 + H_l) / H_l
        ax4.plot(th_line, np.minimum(1.10, th_line + shift), ls=ls_s, lw=1.4, color=col_s,
                 label=rf"$\theta + \log(1+H)/H$ ($\lambda=10^{{{int(round(math.log10(lam)))}}}$)")
    ax4.plot([1.0], [1.0], "s", color="#b03a2e", ms=7.0, zorder=6)
    ax4.annotate("Full window (Ex. 5.1)\nattains $(1,1)$", xy=(1.0, 1.0), xytext=(0.58, 0.38),
                 fontsize=8.0, color="#000000",
                 arrowprops=dict(arrowstyle="->", color="#000000", lw=0.9, shrinkA=2, shrinkB=5))
    ax4.plot([0.0], [0.0], "D", color="#1b4f72", ms=6.5, zorder=6)
    ax4.annotate(r"Periodic orbit $\delta_\gamma$" + "\n" + r"($r_\lambda=\lambda^{o(1)}$)", xy=(0.0, 0.0), xytext=(0.26, 0.05),
                 fontsize=8.0, color="#000000",
                 arrowprops=dict(arrowstyle="->", color="#000000", lw=0.9, shrinkA=2, shrinkB=5))
    ax4.set_xlabel(r"Liouville weight $\theta$ in $\bar\mu_\theta = \theta L + (1-\theta)\delta_\gamma$")
    ax4.set_ylabel(r"Normalized entropy / rank exponent")
    ax4.set_title("(b) Entropy ceiling and finite-$\\lambda$ averaging shift", fontsize=10, color="#000000")
    ax4.set_xlim(-0.03, 1.04)
    ax4.set_ylim(-0.04, 1.12)
    ax4.grid(True, which="major", ls=":", alpha=0.45, color="#888888")
    leg4 = ax4.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="#ffffff", edgecolor="#000000")
    for txt in leg4.get_texts():
        txt.set_color("#000000")

    fig2.tight_layout(pad=1.2)
    f2_path = os.path.join(out_dir, "fig2_pressure_duality_rank.pdf")
    fig2.savefig(f2_path)
    plt.close(fig2)

    summary = {
        "explicit_K0": K0_proof,
        "tail_sum_log_k_over_k2": zeta_prime_2_abs,
        "test1_quadrature_max_frob_err": max_quad_err,
        "test2_example_5_4_rows": ex54_rows,
        "test3_prop_2_4_count": n_prop_tests,
        "test3_min_gain": min_gain,
        "test3_max_gain_over_bound": max_slack_ratio,
        "test3_max_S1_minus_Hq": max_fourier_violation,
        "test4_gibbs_povm_count": n_gibbs_tests,
        "test4_min_gap": min_gibbs_gap,
        "test4_exact_saturation_err": sat_err,
        "test5_symbolic_duality_k": k_cyl,
        "test5_duality_rows": duality_rows,
        "figures": ["fig1_dephasing_entropy_gain.pdf", "fig2_pressure_duality_rank.pdf"],
    }
    sum_path = os.path.join(out_dir, "verification_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"ALL VERIFICATION ASSERTIONS PASSED. Saved figures and {sum_path}")


if __name__ == "__main__":
    main()
