# -*- coding: utf-8 -*-
# 1×2 : (p53, Mdm2) | (p21, PUMA)
# + Affichage: nombre de pics p53 et période moyenne sur le graphe p53

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import tellurium as te

# ========= Temps =========
T0, T1, DT = 0.0, 72.0, 0.1

# ========= Conditions d'entrée (à ajuster) =========
S_CONST     = 13.0
SIGMA_CONST = 110.0   # pour un test simple: Sigma constant

# ========= Détection de pics p53 =========
T_TRANSIENT = 10.0   # on ignore les pics avant ce temps (h)
MIN_DIST_H  = 1.0    # distance minimale entre pics (h)
REL_THRESH  = 0.10   # seuil relatif sur p53 (10% de l'amplitude post-transient)

# ========= Tests "littérature" : tu changes ici =========
PARAM_OVERRIDES = {
    # "delta_M": 1.386,
    # "delta_m": 0.693,
    # "delta_p21": 0.693,
    # "delta_pu": 0.320,
    # "delta_p": 0.5,
}

# ========= Modèle Antimony =========
ant = r"""
model p21_clean()

  compartment C = 1;
  p53 in C; Mdm2_RNA in C; Mdm2 in C; PUMA in C; p21 in C;

  # Inputs (you can override S from Python; Sigma defaults to 100)
  S = 10; Sigma = 100;

  # p53 core
  beta_0 = 0.0005;
  beta_max = 60; K_S = 6; n_beta = 4;
  delta_p = 0.5;

  # Mdm2-mediated p53 removal (Michaelis–Menten) weakened by stress
  ku = 30; K_u = 0.15; K0 = 12; n = 6;
  kcat := ku*(K0^n/(K0^n + S^n));

  # Mdm2 RNA & protein
  k_tr = 0.09; K = 12; delta_m = 0.8; k_tl = 0.6; delta_M = 0.5;

  # STAT1 co-activation (PUMA, p21)
  xi1 = 0.04; xi2 = 0.4; K1 = 45; K2 = 80; s = 4; s1 = 4;
  kappa_1 := xi1 + (1 - xi1)*Sigma^s /(Sigma^s  + K1^s);
  kappa_2 := xi2 + (1 - xi2)*Sigma^s1/(Sigma^s1 + K2^s1);

  # PUMA branch
  beta_PUMA = 0.05; varphi_pu = 1.35; Ka = 15; K_PUMA = 9; delta_pu = 0.05; nS = 2; K_pu = 2;
  fPuma := S^nS/(K_pu^nS + S^nS);

  # p21 branch
  hat_beta_p21 = 0.02; varphi_p21 = 13.8; Kb = 8; K_p21 = 6.3; delta_p21 = 0.1;
  S1 = 28; S2 = 17; nf = 2; n1 = 12;
  f_hill := (S^nf/(S1^nf + S^nf))*(S2^n1/(S2^n1 + S^n1));

  # -------- ODEs (ONE LINE EACH) --------
  p53' = beta_0 + beta_max*S^n_beta/(K_S^n_beta + S^n_beta) - delta_p*p53 - kcat*Mdm2*p53/(p53 + K_u);
  Mdm2_RNA' = k_tr*p53^2*(K/(Sigma + K)) - delta_m*Mdm2_RNA;
  Mdm2' = k_tl*Mdm2_RNA - delta_M*Mdm2;
  PUMA' = kappa_1*(beta_PUMA + varphi_pu*fPuma)*(S^4/(S^4 + Ka^4))*(p53^4/(p53^4 + K_PUMA^4)) - delta_pu*PUMA;
  p21' = kappa_2*(hat_beta_p21 + varphi_p21*f_hill)*(S^4/(S^4 + Kb^4))*(p53^4/(p53^4 + K_p21^4)) - delta_p21*p21;

  # Initial conditions
  p53 = 0; Mdm2_RNA = 0; Mdm2 = 0; PUMA = 0; p21 = 0;

end
"""

def simulate_with_inputs(rr, tspan, S_const, Sigma_const, vars=("p53","Mdm2","p21","PUMA")):
    t0, t1, dt = tspan
    times = np.arange(t0, t1 + 1e-12, dt)
    out = {v: [] for v in vars}; tout = []

    ivp = rr.integrator
    ivp.relative_tolerance = 1e-6
    ivp.absolute_tolerance = 1e-9
    ivp.maximum_num_steps  = 100000

    rr.reset()
    rr.time = times[0]

    for k in range(len(times) - 1):
        rr["S"] = float(S_const)
        rr["Sigma"] = float(Sigma_const)

        res = rr.simulate(times[k], times[k+1], 2, ['time'] + list(vars))
        tout.append(res[-1, 0])
        for i, v in enumerate(vars, start=1):
            out[v].append(res[-1, i])

    tout = np.asarray(tout)
    for v in vars:
        out[v] = np.asarray(out[v])
    return tout, out

def find_peaks_simple(t, y, t_transient=0.0, min_dist_h=1.0, rel_thresh=0.1):
    """
    Détecte des maxima locaux y[i-1] < y[i] > y[i+1] après t_transient,
    applique un seuil relatif (rel_thresh) et une distance minimale min_dist_h.
    """
    t = np.asarray(t); y = np.asarray(y)

    mask = t >= t_transient
    tt = t[mask]; yy = y[mask]
    if len(tt) < 3:
        return np.array([], dtype=int), np.nan, 0

    # Seuil relatif basé sur l'amplitude après transitoire
    y_min = float(np.min(yy))
    y_max = float(np.max(yy))
    thresh = y_min + rel_thresh * (y_max - y_min)

    # indices dans le vecteur "maské"
    cand = np.where((yy[1:-1] > yy[:-2]) & (yy[1:-1] > yy[2:]) & (yy[1:-1] >= thresh))[0] + 1

    # appliquer distance minimale en temps
    kept = []
    last_t = -1e12
    for i in cand:
        if tt[i] - last_t >= min_dist_h:
            kept.append(i)
            last_t = tt[i]

    kept = np.array(kept, dtype=int)
    if len(kept) >= 2:
        periods = np.diff(tt[kept])
        Tmean = float(np.mean(periods))
    else:
        Tmean = np.nan

    # ramener indices au temps global
    global_idx = np.where(mask)[0][kept] if len(kept) > 0 else np.array([], dtype=int)
    return global_idx, Tmean, int(len(global_idx))

def main():
    rr = te.loada(ant)

    # Appliquer les overrides (tests littérature)
    for k, v in PARAM_OVERRIDES.items():
        rr[k] = float(v)

    tt, out = simulate_with_inputs(rr, (T0, T1, DT), S_CONST, SIGMA_CONST)

    # ---- Pic p53 + période moyenne
    peak_idx, Tmean, n_peaks = find_peaks_simple(
        tt, out["p53"],
        t_transient=T_TRANSIENT,
        min_dist_h=MIN_DIST_H,
        rel_thresh=REL_THRESH
    )

    sf = ScalarFormatter(useMathText=True)
    sf.set_powerlimits((-2, 2))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharex=True)

    # Gauche : p53 + Mdm2
    ax = axes[0]
    ax.plot(tt, out["p53"],  lw=2.2, color='limegreen', label="p53")
    ax.plot(tt, out["Mdm2"], lw=2.2, color='red',       label="Mdm2")

    # Marqueurs sur les pics p53
    if len(peak_idx) > 0:
        ax.plot(tt[peak_idx], out["p53"][peak_idx], linestyle="None", marker="o", markersize=4.5, label="p53 peaks")

    ax.set_xlim(T0, T1)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Concentration (a.u.)")
    ax.grid(ls=":", lw=0.7, alpha=0.7)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    ax.yaxis.set_major_formatter(sf)

    # Texte sur le graphe (Npics + Tmean)
    if np.isfinite(Tmean):
        txt = f"N_peaks={n_peaks} | T_mean={Tmean:.2f} h"
    else:
        txt = f"N_peaks={n_peaks} | T_mean=NA"
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.25", alpha=0.25))

    ax.legend(frameon=False)

    # Droite : p21 + PUMA
    ax = axes[1]
    ax.plot(tt, out["p21"],  lw=2.2, label="p21")
    ax.plot(tt, out["PUMA"], lw=2.2, label="PUMA")
    ax.set_xlim(T0, T1)
    ax.set_xlabel("Time (h)")
    ax.grid(ls=":", lw=0.7, alpha=0.7)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    ax.yaxis.set_major_formatter(sf)
    ax.legend(frameon=False)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
