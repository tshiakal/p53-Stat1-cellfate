import tellurium as te
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

# ==== PARAMÈTRES (identiques à ton script) ====
S_max = 25
Sigma_max = 120
Tend = 73
N = 1201
time = np.linspace(0, Tend, N)
dt = time[1] - time[0]

col_p21   = "blue"
col_PUMA  = "tomato"

ST_T0, ST_T1 = 60, 72
ST_SHADE_COLOR = "slategrey"
ST_SHADE_ALPHA = 0.22

EARLY_ALPHA = {"APO": 0.25, "SEN": 0.25, "ARR": 0.25}
colors = {"APO":"#741B7C","SEN":"#F01B0B","ARR":"#229E22","CY":"#0063B1"}

theta_PUMA = [10, 12, 14]
tau_PUMA   = [6, 4, 2]
theta_p21_arr  = [6, 8];   tau_p21_arr  = [6, 4]
theta_p21_sen  = [10, 13]; tau_p21_sen = [6, 4]

mu_PUMA = 4
mu_21   = 2
thetaS_p21 = 14
ALPHA1, ALPHA2 = 0.24, 0.50

# ---- Profils S(t) / Sigma(t) (identiques à ton script) ----
def profile_stress(t, mode, S_max):
    if mode == "decroissant":
        return S_max * np.exp(-t/36)
    elif mode == "croissant":
        return S_max * (1 - np.exp(-t/35))
    elif mode == "pulse":
        out = np.zeros_like(t)
        for t0 in np.arange(0, t[-1], 6):
            out += S_max * ((t >= t0) & (t < t0+2)).astype(float)
        return np.minimum(out, S_max)
    elif mode == "gaussien":
        return S_max * np.exp(-0.5*((t-25)/6)**2)
    else:
        return S_max * np.ones_like(t)

def profile_sigma(t, mode, Sigma_max):
    if mode == "pic_decale":
        lambda_rise = 0.65
        lambda_decay = 0.035
        t_peak = np.log(lambda_rise / lambda_decay) / (lambda_rise - lambda_decay)
        A = Sigma_max / ((1 - np.exp(-lambda_rise * t_peak)) * np.exp(-lambda_decay * t_peak))
        return A * (1 - np.exp(-lambda_rise * t)) * np.exp(-lambda_decay * t)
    elif mode == "sinusoide":
        period = 24
        return Sigma_max * (0.5 + 0.5 * np.sin(2 * np.pi * t / period - np.pi/2))
    else:
        return Sigma_max * np.ones_like(t)

# ---- Décision box (ton style) ----
def draw_decision_box_style2(ax, precoce, final, effective,
                             box_x=0.62, box_y=0.73, width=0.35, height=0.24,
                             fontsize=12, fontfamily="serif", fontweight="normal"):
    def color_decision(decision):
        for k in colors:
            if k in decision:
                return colors[k]
        return "magenta"

    bbox = FancyBboxPatch((box_x, box_y), width, height,
                          boxstyle="round,pad=0.13",
                          ec=color_decision(effective), fc='white',
                          transform=ax.transAxes, mutation_scale=0.05,
                          lw=3, alpha=1, zorder=10)
    ax.add_patch(bbox)

    lineh = height / 3.4
    txt_kw = dict(fontsize=fontsize, weight=fontweight, family=fontfamily,
                  ha='left', va='top', zorder=20, transform=ax.transAxes)

    precoce_txt = f"Early : {precoce if precoce not in ['', None] else 'None'}"
    ax.text(box_x + 0.025, box_y + height - 0.18 * lineh, precoce_txt,
            color=color_decision(precoce), **txt_kw)
    ax.text(box_x + 0.025, box_y + height - 1.22 * lineh, f"Final : {final}",
            color=color_decision(final), **txt_kw)
    ax.text(box_x + 0.025, box_y + height - 2.25 * lineh, f"Eff : {effective}",
            fontsize=fontsize, weight=fontweight, family=fontfamily,
            color=color_decision(effective), ha='left', va='top', zorder=20,
            transform=ax.transAxes)

# ---- Fenêtre glissante tolérante (ton code) ----
def detect_early_zone(signal, t, seuil, tau, tol=0.1, tmax=60):
    idx_max = np.searchsorted(t, tmax)
    window = int(tau / (t[1] - t[0]));  window = max(window, 2)
    mask = (signal[:idx_max] > seuil).astype(int)
    if len(mask) < window:
        return None
    rolling_sum = np.convolve(mask, np.ones(window, dtype=int), 'valid')
    candidates = np.where(rolling_sum >= window*(1-tol))[0]
    if len(candidates) == 0:
        return None
    t0 = t[candidates[0]]
    t1 = t[min(candidates[0]+window, len(t)-1)]
    return t0, t1

# ---- Modèle Antimony (inchangé) ----
ant_base = """
model p21_clean()

  compartment C = 1;
  p53 in C; Mdm2_RNA in C; Mdm2 in C; PUMA in C; p21 in C;

  S = 10; Sigma = 100;

  beta_0 = 0.0005;
  beta_max = 60; K_S = 6; n_beta = 4;
  delta_p = 0.5;

  ku = 30; K_u = 0.15; K0 = 12; n = 6;
  kcat := ku*(K0^n/(K0^n + S^n));

  k_tr = 0.09; K = 12; delta_m = 0.8; k_tl = 0.6; delta_M = 0.5;

  xi1 = 0.04; xi2 = 0.4; K1 = 45; K2 = 80; s = 4; s1 = 4;
  kappa_1 := xi1 + (1 - xi1)*Sigma^s /(Sigma^s  + K1^s);
  kappa_2 := xi2 + (1 - xi2)*Sigma^s1/(Sigma^s1 + K2^s1);

  beta_PUMA = 0.05; varphi_pu = 1.35; Ka = 15; K_PUMA = 9; delta_pu = 0.05; nS = 2; K_pu = 2;
  fPuma := S^nS/(K_pu^nS + S^nS);

  hat_beta_p21 = 0.02; varphi_p21 = 13.8; Kb = 8; K_p21 = 6.3; delta_p21 = 0.1;
  S1 = 28; S2 = 17; nf = 2; n1 = 12;
  f_hill := (S^nf/(S1^nf + S^nf))*(S2^n1/(S2^n1 + S^n1));

  p53' = beta_0 + beta_max*S^n_beta/(K_S^n_beta + S^n_beta) - delta_p*p53 - kcat*Mdm2*p53/(p53 + K_u);
  Mdm2_RNA' = k_tr*p53^2*(K/(Sigma + K)) - delta_m*Mdm2_RNA;
  Mdm2' = k_tl*Mdm2_RNA - delta_M*Mdm2;
  PUMA' = kappa_1*(beta_PUMA + varphi_pu*fPuma)*(S^4/(S^4 + Ka^4))*(p53^4/(p53^4 + K_PUMA^4)) - delta_pu*PUMA;
  p21' = kappa_2*(hat_beta_p21 + varphi_p21*f_hill)*(S^4/(S^4 + Kb^4))*(p53^4/(p53^4 + K_p21^4)) - delta_p21*p21;

  p53 = 0.001; Mdm2_RNA = 1e-7; Mdm2 = 1.5e-7; PUMA = 1e-6; p21 = 1e-6;

end
"""

# ==========================
#   ICI: on garde seulement A,B,C,D
# ==========================
stress_profiles = ["decroissant", "croissant"]     # A,B,C,D = seulement ces 2 lignes
stress_labels   = ["Decaying", "Increasing"]
sigma_profiles  = ["pic_decale", "sinusoide"]      # les 2 colonnes
sigma_labels    = ["Sigma: Peak", "Sigma: Sinusoidal"]

panel_letters = [["A", "B"], ["C", "D"]]

# ---- Figure 2x2 (Style2 only) ----
fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.5))
plt.subplots_adjust(wspace=0.22, hspace=0.28)

for i, stress_profile in enumerate(stress_profiles):
    S_t = profile_stress(time, stress_profile, S_max)
    for j, sigma_profile in enumerate(sigma_profiles):
        Sigma_t = profile_sigma(time, sigma_profile, Sigma_max)

        rr = te.loada(ant_base)
        p21_trace, PUMA_trace = [], []

        for k in range(N):
            rr['S'] = float(S_t[k])
            rr['Sigma'] = float(Sigma_t[k])
            r = rr.simulate(time[k], time[k] + dt, 2, ['time', 'p21', 'PUMA'])
            p21_trace.append(r[-1, 1])
            PUMA_trace.append(r[-1, 2])

        p21 = np.array(p21_trace)
        PUMA = np.array(PUMA_trace)

        ax = axs[i, j]
        ax.plot(time, p21,  color=col_p21,  lw=2)
        ax.plot(time, PUMA, color=col_PUMA, lw=2)

        # Stationary window
        ax.axvspan(ST_T0, ST_T1, color=ST_SHADE_COLOR, alpha=ST_SHADE_ALPHA, lw=0, zorder=0)

        # Early decision (APO > SEN > ARR)
        precoce = "None"
        for seuil, tau_ in zip(theta_PUMA, tau_PUMA):
            zone = detect_early_zone(PUMA, time, seuil, tau_)
            if zone is not None:
                precoce = "APO"
                ax.axvspan(*zone, color=colors["APO"], alpha=EARLY_ALPHA["APO"], lw=0)
                break

        if precoce == "None":
            for seuil_sen, tau_sen in zip(theta_p21_sen, tau_p21_sen):
                zone = detect_early_zone(p21, time, seuil_sen, tau_sen)
                if zone is not None:
                    precoce = "SEN"
                    ax.axvspan(*zone, color=colors["SEN"], alpha=EARLY_ALPHA["SEN"], lw=0)
                    break

        if precoce == "None":
            for seuil21, tau21 in zip(theta_p21_arr, tau_p21_arr):
                zone = detect_early_zone(p21, time, seuil21, tau21)
                if zone is not None:
                    precoce = "ARR"
                    ax.axvspan(*zone, color=colors["ARR"], alpha=EARLY_ALPHA["ARR"], lw=0)
                    break

        # Stationary decision (60–72 h)
        mask_sta = (time >= ST_T0) & (time <= ST_T1)
        p21_sta  = float(np.mean(p21[mask_sta]))
        puma_sta = float(np.mean(PUMA[mask_sta]))

        if (p21_sta < mu_21) and (puma_sta < mu_PUMA):
            final = "CY"
        elif (p21_sta > thetaS_p21) and (puma_sta < mu_PUMA):
            final = "SEN"
        elif (p21_sta >= mu_21) and (puma_sta < mu_PUMA):
            final = "ARR"
        elif (p21_sta < mu_21) and (puma_sta >= mu_PUMA):
            final = "APO"
        elif (p21_sta >= mu_21) and (puma_sta >= mu_PUMA):
            If = puma_sta / (p21_sta + puma_sta)
            final = "ARR" if If < ALPHA1 else ("SEN" if If < ALPHA2 else "APO")
        else:
            final = "CY"

        effective = ("APO" if "APO" in (precoce, final) else
                     "SEN" if "SEN" in (precoce, final) else
                     "ARR" if "ARR" in (precoce, final) else "CY")

        draw_decision_box_style2(ax, precoce, final, effective)

        FS_LABEL = 16   # axes
        FS_TICK  = 14   # ticks

        ax.set_xlabel("Time (h)", fontsize=FS_LABEL)
        ax.set_ylabel(stress_labels[i] if j == 0 else "", fontsize=FS_LABEL)
        ax.tick_params(axis="both", labelsize=FS_TICK)

        if i == 0:
            ax.set_title(sigma_labels[j], fontsize=16)

        ax.set_ylim(0, max(p21.max(), PUMA.max()) * 1.15)
        ax.text(0.01, 0.98, f"({panel_letters[i][j]})",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=14, fontweight="bold", zorder=20)

# Légende globale en bas
legend_handles = [
    Line2D([0],[0], color=col_p21,  lw=3, label="p21"),
    Line2D([0],[0], color=col_PUMA, lw=3, label="PUMA"),
]
plt.tight_layout(rect=[0, 0.08, 1, 0.98])
fig.legend(handles=legend_handles, loc="lower center", ncol=2,
           frameon=False, bbox_to_anchor=(0.5, 0.03),
           handlelength=3.0, columnspacing=2.8, fontsize=16)

# Sauvegarde (optionnel)
plt.savefig("fig8_ABCD_style2_2x2.png", dpi=300)
plt.show()
