# -*- coding: utf-8 -*-
"""
MCF-7 — Population fate (p53–p21–PUMA)
========================================================
BUT (cohérent avec le recadrage du papier):
- Produire des PRÉDICTIONS populationnelles (fractions APO/SEN/ARR/CY) à partir d'une règle single-cell.
- Afficher, à côté des prédictions, des bandes de CONTRAINTES PHÉNOTYPIQUES (trend-level),
  utilisées comme "design constraints" pour construire l'archétype (pas comme une validation littérature).

Sorties (par S0):
- Col1: scatter (S_i vs Sigma_i) coloré par fate
- Col2: bandes de contraintes + marqueur valeur simulée (TRAIT NOIR) + indicateur (✓ contrainte satisfaite / ✗ violée)
- Col3: camembert des fractions simulées

Notes:
- La population est générée UNE fois (Sigma_i, microS_i, g_puma_i/g_p21_i, CI), puis réutilisée pour tous les S0.
- Les bandes CONSTRAINTS_LIST sont des cibles qualitatives/phenotypic targets (pas des "données").
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from pathlib import Path
import tellurium as te

# tqdm (fallback si pas dispo)
try:
    from tqdm import tqdm
except Exception:
    class tqdm:
        def __init__(self, total=None, desc=None, unit=None, **k): self.total = total
        def __enter__(self): return self
        def __exit__(self, exc_type, exc, tb): pass
        def update(self, n=1): pass

# ===================== CONFIG =====================
S_LIST   = [3.5, 10.0, 24.0]
N_CELLS  = 1500
SEED     = 20260119

OUTDIR   = Path("mcf7_population_out")
OUTDIR.mkdir(parents=True, exist_ok=True)

ORDER = ["APO", "SEN", "ARR", "CY"]

COL = {
    "APO": "#CC79A7",
    "SEN": "#D55E00",
    "ARR": "#009E73",
    "CY" : "#0072B2",
}
FS_LABEL = 16
FS_TICK  = 13
FS_TITLE = 15
FS_LEG   = 14

# ===================== CONTRAINTES (alignées sur S_LIST) =====================
# IMPORTANT: ce sont des bandes de contraintes phénotypiques (trend-level) pour l'archétype,
# pas une "validation littérature". Elles servent à vérifier la cohérence qualitative du profil.
CONSTRAINTS_LIST = [
    # S=3.5
    dict(CY=(0.15, 0.35), ARR=(0.15, 0.30), SEN=(0.35, 0.55), APO=(0.00, 0.08)),

    # S=10
    dict(CY=(0.00, 0.10), ARR=(0.30, 0.35), SEN=(0.50, 0.70), APO=(0.00, 0.05)),

    # S=24
    dict(CY=(0.00, 0.05), ARR=(0.00, 0.10), SEN=(0.70, 0.95), APO=(0.00, 0.10)),
]

# ===================== ANT (modèle tel qu'utilisé pour les simulations) =====================
ANT = r"""
model p21_PUMA_mcf7()
  compartment C = 1;
  p53 in C; Mdm2_RNA in C; Mdm2 in C; PUMA in C; p21 in C;

  S = {S}; Sigma = {Sigma};

  beta_0 = 0.0005;
  beta_max = 60; K_S = 6; n_beta = 4;
  delta_p = 0.5;

  ku = 30; K_u = 0.15; K0 = 12; n = 6;
  kcat := ku*(K0^n/(K0^n + S^n));

  k_tr = 0.07; K = 12; delta_m = 0.4; k_tl = 0.6; delta_M = 0.4;

  xi1 = 0.04; xi2 = 0.40; K1 = 45; K2 = 80; s = 4; s1 = 4;
  kappa_1 := xi1 + (1 - xi1)*Sigma^s /(Sigma^s + K1^s);
  kappa_2 := xi2 + (1 - xi2)*Sigma^s1/(Sigma^s1 + K2^s1);

  beta_PUMA = 0.6; varphi_pu = 0.12;   Ka = 15; K_PUMA = 9;  delta_pu = 0.05;
  hat_beta_p21 = 0.80; varphi_p21 = 14.8; K_p21 = 6.3; Kb = 8.0; delta_p21 = 0.10;

  S1 = 28; S2 = 17; nf = 2; n1 = 12; nS = 2; K_pu = 2;
  f_hill := (S^nf/(S1^nf + S^nf))*(S2^n1/(S2^n1 + S^n1));
  fPuma  := S^nS/(K_pu^nS + S^nS);

  p53'  = beta_0 + beta_max*S^n_beta/(K_S^n_beta + S^n_beta) - delta_p*p53 - kcat*Mdm2*p53/(p53 + K_u);
  Mdm2_RNA' = k_tr*p53^2*(K/(Sigma + K)) - delta_m*Mdm2_RNA - k_tl*Mdm2_RNA;
  Mdm2'     = k_tl*Mdm2_RNA - delta_M*Mdm2;
  PUMA'     = kappa_1*(beta_PUMA + varphi_pu*fPuma)*(S^4/(S^4 + Ka^4))*(p53^4/(p53^4 + K_PUMA^4)) - delta_pu*PUMA;
  p21'      = kappa_2*(hat_beta_p21 + varphi_p21*f_hill)*(S^4/(S^4 + Kb^4))*(p53^4/(p53^4 + K_p21^4)) - delta_p21*p21;

  p53=0; Mdm2_RNA=0; Mdm2=0; PUMA=0; p21=0;
end
"""

# ==========================================================
# ==== RÈGLES SINGLE-CELL (seuils/durées/alphas) ============
# ==========================================================
TAU_MIN = 6.0

TH_PUMA = (14.5, 15.5, 16.5)
TA_PUMA = (TAU_MIN, TAU_MIN, TAU_MIN)

TH_SEN  = (18.50, 20.0)
TA_SEN  = (TAU_MIN, TAU_MIN)

TH_ARR  = (3.0, 4.5)
TA_ARR  = (TAU_MIN, TAU_MIN)

# Stationnaire (60–72 h)
MU_PU   = 2.00
MU_21   = 3.5
THETA_S = 7.4

# Alphas
ALPHA1, ALPHA2 = 0.35, 0.675

# ==========================================================
# ==== POPULATION (g_puma/g_p21 + CI) =======================
# ==========================================================
ARCH = dict(
    Sigma_mean=80.0, Sigma_cv=0.25,
    microS_cv=0.05,

    # g_puma / g_p21 anti-corrélés
    g_cv=0.30,

    # CI p21(0): LOW / ARR / SEN
    p21_frac_sen=0.45,
    p21_frac_arr=0.25,
    p21_frac_low=0.30,

    p21_sen_mean=45.0,
    p21_sen_cv=0.25,

    p21_arr_mean=9.0,
    p21_arr_cv=0.25,

    p21_low_mean=1.0,
    p21_low_cv=0.60,

    # CI PUMA(0) faible
    frac_high_puma=0.05,
    puma_high_mean=0.9 * MU_PU,
    puma_high_cv=0.35,
    puma_low_mean=0.05,
    puma_low_cv=0.80,
)

def _ln_params_from_cv(mean, cv):
    mean = max(float(mean), 1e-12)
    if cv <= 0:
        return np.log(mean), 0.0
    s2 = np.log(1 + cv**2)
    mu = np.log(mean) - 0.5*s2
    return mu, np.sqrt(s2)

def lognormal(mean, cv, size, rng):
    mu, s = _ln_params_from_cv(mean, cv)
    return rng.lognormal(mu, s, size=size)

# ===================== Détection early =====================
def detect_early_zone(signal, t, seuil, tau, tol=0.1, tmax=60.0):
    idx_max = np.searchsorted(t, tmax)
    dt = t[1] - t[0]
    win = max(1, int(tau / dt))
    mask = (signal[:idx_max] > seuil).astype(int)
    roll = np.convolve(mask, np.ones(win, dtype=int), "valid")
    hit = np.where(roll >= win * (1 - tol))[0]
    if hit.size:
        i0 = hit[0]
        return (t[i0], t[min(i0 + win, len(t) - 1)])
    return None

def _overlap(w1, w2):
    if (w1 is None) or (w2 is None):
        return None
    lo, hi = max(w1[0], w2[0]), min(w1[1], w2[1])
    return (lo, hi) if hi > lo else None

def _wmax(x, t, w):
    if w is None:
        return 0.0
    m = (t >= w[0]) & (t <= w[1])
    return float(np.max(x[m])) if np.any(m) else 0.0

# ===================== Décision (2 alphas) =====================
def classify_two_alphas(t, p21, PUMA):
    zP   = [detect_early_zone(PUMA, t, th, ta) for th, ta in zip(TH_PUMA, TA_PUMA)]
    zSEN = [detect_early_zone(p21,  t, th, ta) for th, ta in zip(TH_SEN,  TA_SEN )]
    zARR = [detect_early_zone(p21,  t, th, ta) for th, ta in zip(TH_ARR,  TA_ARR )]

    early = "None"

    # Fenêtre mixte (PUMA et p21)
    for zp in zP:
        if zp is None:
            continue
        zP21 = next((z for z in zSEN if z is not None), None)
        if zP21 is None:
            zP21 = next((z for z in zARR if z is not None), None)
        if zP21 is None:
            continue
        both = _overlap(zp, zP21)
        if both is None:
            continue
        Pm = _wmax(PUMA, t, both)
        Sm = _wmax(p21,  t, both)
        Ip = Pm/(Pm + Sm) if (Pm + Sm) > 0 else np.nan
        if   Ip < ALPHA1: early = "ARR"
        elif Ip < ALPHA2: early = "SEN"
        else:             early = "APO"
        break

    if early == "None":
        if any(z is not None for z in zSEN):
            early = "SEN"
        elif any(z is not None for z in zARR):
            early = "ARR"
        elif any(z is not None for z in zP):
            early = "APO"

    # Stationnaire (60–72 h)
    m = (t >= 60.0) & (t <= 72.0)
    p21s  = float(np.mean(p21[m]))
    pumas = float(np.mean(PUMA[m]))
    If = pumas/(pumas + p21s) if (pumas + p21s) > 0 else np.nan

    if   (p21s < MU_21) and (pumas < MU_PU):
        final = "CY"
    elif (p21s > THETA_S) and (pumas < MU_PU):
        final = "SEN"
    elif (p21s >= MU_21) and (pumas < MU_PU):
        final = "ARR"
    elif (p21s < MU_21) and (pumas >= MU_PU):
        final = "APO"
    else:
        if   If < ALPHA1: final = "ARR"
        elif If < ALPHA2: final = "SEN"
        else:             final = "APO"

    # Severity-first (effective fate)
    if   ("APO" in (early, final)): return "APO"
    elif ("SEN" in (early, final)): return "SEN"
    elif ("ARR" in (early, final)): return "ARR"
    else:                           return "CY"

# ==========================================================
# ==== Population fixe ======================================
# ==========================================================
def build_population(N, seed=SEED):
    rng = np.random.default_rng(seed)

    Sigma_i = lognormal(ARCH["Sigma_mean"], ARCH["Sigma_cv"], size=N, rng=rng)
    microS  = lognormal(1.0, ARCH["microS_cv"], size=N, rng=rng)

    # g_puma / g_p21 anti-corrélés
    s = np.sqrt(np.log(1 + ARCH["g_cv"]**2))
    z = rng.normal(0.0, 1.0, size=N)
    g_puma = np.exp(+s * z)
    g_p21  = np.exp(-s * z)

    # CI p21(0): LOW / ARR / SEN
    f_sen, f_arr, f_low = float(ARCH["p21_frac_sen"]), float(ARCH["p21_frac_arr"]), float(ARCH["p21_frac_low"])
    if abs((f_sen + f_arr + f_low) - 1.0) > 1e-9:
        raise ValueError("p21_frac_sen + p21_frac_arr + p21_frac_low doit faire 1.0")

    u = rng.random(N)
    is_sen = (u < f_sen)
    is_arr = (u >= f_sen) & (u < f_sen + f_arr)
    is_low = ~(is_sen | is_arr)

    p21_0 = np.zeros(N, dtype=float)
    p21_0[is_sen] = lognormal(ARCH["p21_sen_mean"], ARCH["p21_sen_cv"], size=is_sen.sum(), rng=rng)
    p21_0[is_arr] = lognormal(ARCH["p21_arr_mean"], ARCH["p21_arr_cv"], size=is_arr.sum(), rng=rng)
    p21_0[is_low] = lognormal(ARCH["p21_low_mean"], ARCH["p21_low_cv"], size=is_low.sum(), rng=rng)

    # CI PUMA(0)
    is_high_pu = (rng.random(N) < float(ARCH["frac_high_puma"]))
    pu_0 = np.zeros(N, dtype=float)
    pu_0[is_high_pu]  = lognormal(ARCH["puma_high_mean"], ARCH["puma_high_cv"], size=is_high_pu.sum(), rng=rng)
    pu_0[~is_high_pu] = lognormal(ARCH["puma_low_mean"],  ARCH["puma_low_cv"],  size=(~is_high_pu).sum(), rng=rng)

    return dict(Sigma=Sigma_i, microS=microS, g_puma=g_puma, g_p21=g_p21, p21_0=p21_0, pu_0=pu_0)

# ==========================================================
# ==== Simulation population =================================
# ==========================================================
def simulate_population(S0, pop):
    rr = te.loada(ANT.format(S=S0, Sigma=ARCH["Sigma_mean"]))
    N = len(pop["Sigma"])

    fates = np.empty(N, dtype=object)
    S_arr = np.empty(N, dtype=float)
    Sigma_arr = np.empty(N, dtype=float)

    with tqdm(total=N, desc=f"S={S0:g}", unit="cell") as bar:
        for i in range(N):
            rr.resetAll()

            S_i = float(S0) * float(pop["microS"][i])
            Sigma_i = float(pop["Sigma"][i])

            rr["S"] = S_i
            rr["Sigma"] = Sigma_i

            # Levier branches (archétype): g_puma / g_p21
            rr["varphi_pu"]  = 0.12 * float(pop["g_puma"][i])
            rr["varphi_p21"] = 14.8 * float(pop["g_p21"][i])

            # Conditions initiales
            rr["p21"]  = float(pop["p21_0"][i])
            rr["PUMA"] = float(pop["pu_0"][i])

            sim = rr.simulate(0, 72.0, 1201, ["time", "p21", "PUMA"])
            fates[i] = classify_two_alphas(sim[:, 0], sim[:, 1], sim[:, 2])

            S_arr[i] = S_i
            Sigma_arr[i] = Sigma_i
            bar.update(1)

    return fates, S_arr, Sigma_arr

# ==========================================================
# ==== Plot helpers =========================================
# ==========================================================
def fracs(fates):
    c = Counter(fates)
    tot = sum(c.values())
    return {k: c.get(k, 0) / tot for k in ORDER}

def plot_constraint_panel(ax, sim_fracs, bands, title="Prediction vs constraint bands (MCF-7)"):
    # ---- tailles (article) ----
    FS_LABEL = 16   # label d'axe
    FS_TICK  = 12   # ticks (dont CY/ARR/SEN/APO)
    FS_TITLE = 14   # titre du subplot
    FS_SYMB  = 14   # ✓ / ✗

    ymap = {lab: j for j, lab in enumerate(ORDER)}
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels(ORDER, fontsize=FS_TICK)

    ax.set_xlim(0, 1.03)
    ax.set_xlabel("Fraction", labelpad=2, fontsize=FS_LABEL)
    ax.set_title(title, fontsize=FS_TITLE)

    ax.tick_params(axis="x", labelsize=FS_TICK)
    ax.grid(False)

    for fate in ORDER:
        y = ymap[fate]
        lo, hi = bands.get(fate, (0.0, 0.0))
        val = float(sim_fracs.get(fate, 0.0))
        ok = (lo <= val <= hi)

        # Bande (horizontale colorée)
        ax.plot([lo, hi], [y, y], lw=10, solid_capstyle="butt",
                color=COL.get(fate, "#888"), alpha=0.92)

        # Trait noir : valeur prédite
        ax.plot([val], [y], marker="|", ms=18, mew=3, color="black")

        symb = "✓" if ok else "✗"
        symb_color = "#2ca02c" if ok else "crimson"
        ax.text(1.01, y, symb, color=symb_color, va="center", ha="left",
                transform=ax.get_yaxis_transform(),
                fontsize=FS_SYMB, fontweight="bold")

def set_xticks_with_variability(ax, S0, S_arr):
    qlo, qhi = np.percentile(S_arr, [2.5, 97.5])
    margin = 0.05 * max(1e-9, qhi - qlo)
    ax.set_xlim(qlo - margin, qhi + margin)
    ax.set_xticks([qlo, float(S0), qhi])
    ax.set_xticklabels([f"{qlo:.2f}", f"{float(S0):g}", f"{qhi:.2f}"])
    ax.tick_params(axis="x", length=4)

def plot_pie_panel(ax, sim_fracs, title, show_threshold_pct=1.5, pct_decimals=0, inside_distance=0.72):
    # ---- tailles (article / figure multi-panels) ----
    FS_TITLE = 16
    FS_PCT   = 14   # pourcentages dans le camembert
    FS_LEG   = 14   # légende sous le camembert

    sizes  = [sim_fracs.get(k, 0.0) for k in ORDER]
    colors = [COL[k] for k in ORDER]
    eps = 1e-12
    sizes = [max(s, eps) for s in sizes]

    def _autopct(pct):
        return (f"{pct:.{pct_decimals}f}%") if pct >= show_threshold_pct else ""

    wedges, texts, autotexts = ax.pie(
        sizes, startangle=90, colors=colors,
        autopct=_autopct, pctdistance=inside_distance,
        wedgeprops=dict(linewidth=0.6, edgecolor="white")
    )

    for txt in autotexts:
        txt.set_fontsize(FS_PCT)
        txt.set_color("white")
        txt.set_weight("bold")

    pct_vals = [f"{100*s:.{pct_decimals}f}%" for s in sizes]
    legend_labels = [f"{lab} ({p})" for lab, p in zip(ORDER, pct_vals)]

    ax.legend(
        wedges, legend_labels,
        loc="lower center", bbox_to_anchor=(0.5, -0.12),
        ncol=4, fontsize=FS_LEG, frameon=False
    )

    ax.set_title(title, fontsize=FS_TITLE)
    ax.set_aspect("equal")


# ==========================================================
# ==== MAIN ==================================================
# ==========================================================
if __name__ == "__main__":
    if len(CONSTRAINTS_LIST) != len(S_LIST):
        raise ValueError("CONSTRAINTS_LIST doit avoir la même longueur que S_LIST (alignement par index).")

    pop = build_population(N_CELLS, seed=SEED)

    n_rows = len(S_LIST)
    fig, axes = plt.subplots(n_rows, 3, figsize=(16.0, 4.6 * n_rows), sharey=False)
    if n_rows == 1:
        axes = np.array([axes])

    rows = []

    for i, S0 in enumerate(S_LIST):
        fates, S_arr, Sigma_arr = simulate_population(S0, pop)
        fr_sim = fracs(fates)
        rows.append([S0] + [fr_sim.get(k, 0.0) for k in ORDER])

        # ---- Colonne 1 : scatter ----
        ax_sc = axes[i, 0]
        for fate in ORDER[::-1]:
            idx = np.where(fates == fate)[0]
            if len(idx):
                ax_sc.scatter(S_arr[idx], Sigma_arr[idx], s=18, c=COL[fate],
                              edgecolor="k", linewidths=0.25, alpha=0.9, label=fate)

        set_xticks_with_variability(ax_sc, S0, S_arr)
        ax_sc.set_xlabel("S (stress)", fontsize=FS_LABEL)
        ax_sc.set_ylabel("Sigma (STAT1)", fontsize=FS_LABEL)
        ax_sc.tick_params(axis="both", labelsize=FS_TICK)

        if i == 0:
            ax_sc.legend(loc="upper right", ncol=4, frameon=True, fontsize=FS_LEG)
    

        ax_sc.grid(ls=":", lw=0.6, alpha=0.6)

        # ---- Colonne 2 : contraintes ----
        ax_cb = axes[i, 1]
        bands = CONSTRAINTS_LIST[i]
        plot_constraint_panel(ax_cb, fr_sim, bands, title="Prediction vs constraint bands (MCF-7)")
        ax_cb.text(0.5, -0.42,
                   "  ".join([f"{k}:{fr_sim.get(k, 0.0):.02f}" for k in ORDER]),
                   ha="center", va="top", transform=ax_cb.transAxes, fontsize=15)

        # ---- Colonne 3 : camembert ----
        ax_pie = axes[i, 2]
        plot_pie_panel(ax_pie, fr_sim, title=f"Predicted fractions (N={N_CELLS})")

    fig.suptitle("MCF-7 — Population predictions — (g_puma/g_p21 + IC) — early+stationary rule",
                 fontsize=12.5, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98])

    png = OUTDIR / "MCF7_population_predictions_S35_10_24.png"
    plt.savefig(png, dpi=300, bbox_inches="tight")
    plt.show()
    print("Saved figure:", png)

    # CSV résumé
    import csv
    summary_csv = OUTDIR / "summary_predictions_S35_10_24.csv"
    with open(summary_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["S0"] + ORDER)
        for r in rows:
            w.writerow(r)
    print("Saved CSV:", summary_csv)
