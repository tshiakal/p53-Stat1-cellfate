# -*- coding: utf-8 -*-
# ===============================================================
# 2×3 maps (S, Sigma): Row1 = maxima [p53, p21, PUMA]; Row2 = amplitudes [p53, p21, PUMA]
# + Hopf on/off curves delimiting oscillatory region
# Compact single-line tqdm progress bar
# ===============================================================

import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import eigvals
from scipy.optimize import fsolve
import tellurium as te

# tqdm (single-line)
try:
    from tqdm import tqdm
except Exception:
    class tqdm:
        def __init__(self, iterable=None, total=None, desc=None, ncols=None):
            self.it = iterable or range(total or 0)
        def __iter__(self):
            for x in self.it: yield x
        def update(self, *a, **k): pass
        def close(self): pass

# ===============================================================
# --- Antimony model (p21_clean) ---
# ===============================================================
ant_str = r'''
model p21_clean()

  compartment C = 1;
  p53 in C; Mdm2_RNA in C; Mdm2 in C; PUMA in C; p21 in C;

  # Inputs
  S = 10; Sigma = 100;

  # p53 core
  beta_0 = 0.0005;
  beta_max = 60; K_S = 6; n_beta = 4;
  delta_p = 0.5;

  # Mdm2-mediated p53 removal
  ku = 30; K_u = 0.15; K0 = 12; n = 6;
  kcat := ku*(K0^n/(K0^n + S^n));

  # Mdm2 RNA & protein
  k_tr = 0.09; K = 12; delta_m = 0.8; k_tl = 0.6; delta_M = 0.5;

  # STAT1 co-activation (PUMA, p21)
  xi1 = 0.04; xi2 = 0.4; K1 = 45; K2 = 80; s = 4; s1 = 4;
  kappa_1 := xi1 + (1 - xi1)*Sigma^s /(Sigma^s  + K1^s);
  kappa_2 := xi2 + (1 - xi2)*Sigma^s1/(Sigma^s1 + K2^1);

  # PUMA branch
  beta_PUMA = 0.05; varphi_pu = 1.35; Ka = 15; K_PUMA = 9; delta_pu = 0.05; nS = 2; K_pu = 2;
  fPuma := S^nS/(K_pu^nS + S^nS);

  # p21 branch
  hat_beta_p21 = 0.02; varphi_p21 = 13.8; Kb = 8; K_p21 = 6.3; delta_p21 = 0.1;
  S1 = 28; S2 = 17; nf = 2; n1 = 12;
  f_hill := (S^nf/(S1^nf + S^nf))*(S2^n1/(S2^n1 + S^n1));

  # --- ODEs (single-line) ---
  p53' = beta_0 + beta_max*S^n_beta/(K_S^n_beta + S^n_beta) - delta_p*p53 - kcat*Mdm2*p53/(p53 + K_u);
  Mdm2_RNA' = k_tr*p53^2*(K/(Sigma + K)) - delta_m*Mdm2_RNA;
  Mdm2' = k_tl*Mdm2_RNA - delta_M*Mdm2;
  PUMA' = kappa_1*(beta_PUMA + varphi_pu*fPuma)*(S^4/(S^4 + Ka^4))*(p53^4/(p53^4 + K_PUMA^4)) - delta_pu*PUMA;
  p21' = kappa_2*(hat_beta_p21 + varphi_p21*f_hill)*(S^4/(S^4 + Kb^4))*(p53^4/(p53^4 + K_p21^4)) - delta_p21*p21;

  # Initials
  p53 = 0; Mdm2_RNA = 0; Mdm2 = 0; PUMA = 0; p21 = 0;

end
'''

# ===============================================================
# --- Helpers ---
# ===============================================================
def simple_amplitude(segment: np.ndarray) -> float:
    if segment.size == 0 or not np.isfinite(segment).any():
        return np.nan
    return float(np.nanmax(segment) - np.nanmean(segment))

# --- Parameters for Jacobian ---
P = dict(beta_0=0.0005, beta_max=60, K_S=6, n_beta=4,
         delta_p=0.5, ku=30, K_u=0.15, K0=12, n=6,
         k_tr=0.09, K=12, delta_m=0.8, k_tl=0.6, delta_M=0.5,
         xi1=0.04, xi2=0.4, K1=45, K2=80, s=4, s1=4,
         beta_PUMA=0.05, varphi_pu=1.35, Ka=15, K_PUMA=9, delta_pu=0.05,
         hat_beta_p21=0.02, varphi_p21=13.8, K_p21=6.3, delta_p21=0.1,
         Kb=8, S1=28, S2=17, nf=2, n1=12, nS=2, K_pu=2)

def odes_vec(X, S, Sigma, p=P):
    p53, Mdm2_RNA, Mdm2, PUMA, p21 = X
    beta_p = p['beta_max'] * S**p['n_beta'] / (p['K_S']**p['n_beta'] + S**p['n_beta'])
    kcat   = p['ku'] * p['K0']**p['n'] / (p['K0']**p['n'] + S**p['n'])
    kappa_1 = p['xi1'] + (1 - p['xi1'])*Sigma**p['s'] /(Sigma**p['s']  + p['K1']**p['s'])
    kappa_2 = p['xi2'] + (1 - p['xi2'])*Sigma**p['s1']/(Sigma**p['s1'] + p['K2']**p['s1'])
    f_hill = (S**p['nf']/(p['S1']**p['nf'] + S**p['nf']))*(p['S2']**p['n1']/(p['S2']**p['n1'] + S**p['n1']))
    fPuma  = S**p['nS']/(p['K_pu']**p['nS'] + S**p['nS'])
    dp53  = p['beta_0'] + beta_p - p['delta_p']*p53 - kcat*Mdm2*p53/(p53 + p['K_u'])
    dRNA  = p['k_tr']*p53**2*(p['K']/(Sigma + p['K'])) - p['delta_m']*Mdm2_RNA
    dMdm2 = p['k_tl']*Mdm2_RNA - p['delta_M']*Mdm2
    dPUMA = kappa_1*(p['beta_PUMA'] + p['varphi_pu']*fPuma)*(S**4/(S**4 + p['Ka']**4))*(p53**4/(p53**4 + p['K_PUMA']**4)) - p['delta_pu']*PUMA
    dp21  = kappa_2*(p['hat_beta_p21'] + p['varphi_p21']*f_hill)*(S**4/(S**4 + p['Kb']**4))*(p53**4/(p53**4 + p['K_p21']**4)) - p['delta_p21']*p21
    return np.array([dp53, dRNA, dMdm2, dPUMA, dp21])

def leading_real_part(X0, S, Sigma, eps=1e-7):
    fun = lambda X: odes_vec(X, S, Sigma)
    eq, info, ier, _ = fsolve(fun, X0, full_output=True, xtol=1e-10, maxfev=2000)
    if ier != 1 or not np.isfinite(eq).all():
        return np.nan, X0
    n = len(eq); J = np.zeros((n, n))
    f0 = odes_vec(eq, S, Sigma)
    for k in range(n):
        Xh = eq.copy(); Xh[k] += eps
        J[:, k] = (odes_vec(Xh, S, Sigma) - f0) / eps
    vals = eigvals(J)
    idx = np.argmax(np.abs(np.imag(vals)))
    return float(np.real(vals[idx])), eq

def hopf_loci(Sigma_grid, S_scan):
    S_on  = np.full_like(Sigma_grid, np.nan)
    S_off = np.full_like(Sigma_grid, np.nan)
    for i, Sig in enumerate(tqdm(Sigma_grid, desc="Hopf loci", ncols=90)):
        X0 = np.array([1, 1, 1, 1, 1], float)
        reals = []
        for S in S_scan:
            val, X0 = leading_real_part(X0, S, Sig)
            reals.append(val)
        reals = np.array(reals)
        cross = np.where(np.isfinite(reals[:-1]*reals[1:]) & (reals[:-1]*reals[1:] < 0))[0]
        if len(cross) >= 1:
            k = cross[0]
            y0, y1 = reals[k], reals[k+1]; x0, x1 = S_scan[k], S_scan[k+1]
            S_on[i]  = x0 + (0 - y0)*(x1 - x0)/(y1 - y0)
        if len(cross) >= 2:
            k = cross[-1]
            y0, y1 = reals[k], reals[k+1]; x0, x1 = S_scan[k], S_scan[k+1]
            S_off[i] = x0 + (0 - y0)*(x1 - x0)/(y1 - y0)
    return S_on, S_off

# ===============================================================
# --- Simulation grid ---
# ===============================================================
S_min, S_max, N_S             = 2.0, 25.0, 100
Sigma_min, Sigma_max, N_Sigma = 0.0, 360.0, 100
S_vals     = np.linspace(S_min, S_max, N_S)
Sigma_vals = np.linspace(Sigma_min, Sigma_max, N_Sigma)

T_end = 72.0; dt = 0.05
N_pts = int(T_end/dt) + 1
t_stat = 60.0; i_stat = int(t_stat/dt)

max_p53 = np.full((N_Sigma, N_S), np.nan)
max_p21 = np.full((N_Sigma, N_S), np.nan)
max_puma = np.full((N_Sigma, N_S), np.nan)
amp_p53 = np.full((N_Sigma, N_S), np.nan)
amp_p21 = np.full((N_Sigma, N_S), np.nan)
amp_puma = np.full((N_Sigma, N_S), np.nan)

# --- Single-line progress bar ---
total_iter = len(Sigma_vals) * len(S_vals)
pbar = tqdm(total=total_iter, desc="Scanning (S, Σ)", ncols=100)

for i, Sigma in enumerate(Sigma_vals):
    for j, S in enumerate(S_vals):
        try:
            rr = te.loada(ant_str)
            rr['Sigma'] = float(Sigma)
            rr['S'] = float(S)
            sim = rr.simulate(0, T_end, N_pts, ['time', 'p53', 'p21', 'PUMA'])
            p53_all, p21_all, puma_all = sim[:,1], sim[:,2], sim[:,3]
            max_p53[i,j]  = np.nanmax(p53_all)
            max_p21[i,j]  = np.nanmax(p21_all)
            max_puma[i,j] = np.nanmax(puma_all)
            amp_p53[i,j]  = simple_amplitude(p53_all[i_stat:])
            amp_p21[i,j]  = simple_amplitude(p21_all[i_stat:])
            amp_puma[i,j] = simple_amplitude(puma_all[i_stat:])
        except Exception:
            pass
        pbar.update(1)
pbar.close()

# ===============================================================
# --- Hopf loci ---
# ===============================================================
S_scan = np.linspace(S_min, S_max, 100)
S_on, S_off = hopf_loci(Sigma_vals, S_scan)

# ===============================================================
# --- Plot 2×3 maps ---
# ===============================================================
extent = [S_min, S_max, Sigma_min, Sigma_max]
cmap = plt.get_cmap('cubehelix')
# ---- Poster font sizes (adjust if needed) ----
# ---- A0 poster font sizes ----
FS_LABEL = 18
FS_TICK  = 13
FS_TITLE = 18
FS_CBAR  = 14
FS_LEG   = 14


def draw(ax, data, title):
    im = ax.imshow(data, origin='lower', extent=extent, aspect='auto',
                   cmap=cmap, vmin=np.nanmin(data), vmax=np.nanmax(data))

    ax.set_xlabel(r'$S$', fontsize=FS_LABEL)
    ax.set_ylabel(r'$\Sigma$', fontsize=FS_LABEL)
    ax.set_title(title, fontsize=FS_TITLE, pad=6)


    ax.tick_params(axis='both', labelsize=FS_TICK)

    cb = plt.colorbar(im, ax=ax)
    cb.set_label('a.u.', fontsize=FS_CBAR)
    cb.ax.tick_params(labelsize=FS_TICK)

    m_on = np.isfinite(S_on)
    m_off = np.isfinite(S_off)
    ax.plot(S_on[m_on], Sigma_vals[m_on], ls=':', lw=2.6)
    ax.plot(S_off[m_off], Sigma_vals[m_off], ls='-.', lw=2.6)

    im.cmap.set_bad(color='white')
    return im



fig, axs = plt.subplots(2, 3, figsize=(20, 11), constrained_layout=True)

draw(axs[0,0], max_p53,  '(A1) Max p53')
draw(axs[0,1], max_p21,  '(A2) Max p21')
draw(axs[0,2], max_puma, '(A3) Max PUMA')
draw(axs[1,0], amp_p53,  '(B1) Amplitude p53')
draw(axs[1,1], amp_p21,  '(B2) Amplitude p21')
draw(axs[1,2], amp_puma, '(B3) Amplitude PUMA')
axs[0,0].legend(['$S^*_{on}(\\Sigma)$', '$S^*_{off}(\\Sigma)$'],
                loc='upper right', fontsize=FS_LEG, frameon=True)



import os
os.makedirs("p21pu_maps", exist_ok=True)
fig.savefig("p21pu_maps/maps_2x3_S_Sigma.png", dpi=300, bbox_inches='tight')
fig.savefig("p21pu_maps/maps_2x3_S_Sigma.pdf", bbox_inches='tight')
plt.show()
