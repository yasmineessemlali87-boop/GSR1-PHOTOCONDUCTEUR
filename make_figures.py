# -*- coding: utf-8 -*-
"""
Genere les figures du rapport (dossier figures/) et imprime le tableau de
valeurs utilise dans le rapport.

    python make_figures.py
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrow, FancyArrowPatch

from physics import (
    MaterialParams, power_budget, illumination_sweep, simulate_message,
    comparison_table, reflection_oblique_coefficient, skin_depth,
)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------------------
# style commun, lisible en impression
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.edgecolor": "#444",
    "axes.grid": True,
    "grid.color": "#dcdcdc",
    "grid.linewidth": 0.7,
    "legend.fontsize": 8,
    "xtick.direction": "out",
    "ytick.direction": "out",
})

C_R = "#c0392b"
C_T = "#1f6fb2"
C_S = "#1e8449"
C_P = "#8e44ad"


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  ->", os.path.relpath(path))
    return path


# ---------------------------------------------------------------------------
# Figure 1 : schema du principe
# ---------------------------------------------------------------------------
def fig_schema():
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.15, 6.0)
    ax.axis("off")

    # --- silicium (semi-infini) + interface -------------------------
    ax.add_patch(Rectangle((0.0, 0.0), 10.0, 2.2, facecolor="#e9eef5",
                           edgecolor="none", zorder=0))
    ax.plot([0.0, 10.0], [2.2, 2.2], color="#333", lw=2.2, zorder=3)
    ax.text(0.25, 1.85, "SILICIUM  semi-infini  $\\eta_2(\\sigma)$", fontsize=9,
            color="#33475e")
    ax.text(0.25, 0.30, "l'energie entrante est absorbee en profondeur"
                        " (peau : 0,2 - 0,8 mm)",
            fontsize=7.5, color="#6b7a8c", style="italic")
    ax.text(0.25, 5.55, "AIR   $\\eta_1=\\eta_0=377\\ \\Omega$", fontsize=9, color="#333")

    # --- onde incidente / reflechie ---------------------------------
    ax.annotate("", xy=(3.35, 2.30), xytext=(3.35, 5.05),
                arrowprops=dict(arrowstyle="-|>", lw=2.4, color=C_T), zorder=4)
    ax.text(2.05, 3.95, "onde incidente\n40 GHz   $P_i$", color=C_T, fontsize=8.5,
            ha="right", va="center")
    ax.annotate("", xy=(4.55, 4.95), xytext=(4.55, 2.32),
                arrowprops=dict(arrowstyle="-|>", lw=2.4, color=C_R), zorder=4)
    ax.text(4.85, 3.95, "onde reflechie\n$P_r=R\\,P_i$", color=C_R, fontsize=8.5,
            ha="left", va="center")

    # --- eclairage ---------------------------------------------------
    for x in (6.55, 7.35, 8.15, 8.95):
        ax.annotate("", xy=(x, 2.35), xytext=(x, 4.95),
                    arrowprops=dict(arrowstyle="-|>", lw=1.3, color=C_P,
                                    alpha=0.85), zorder=4)
    ax.text(7.75, 5.45, "eclairement  $\\Phi$   (850 nm)", color=C_P, fontsize=8.5,
            ha="center", va="center")

    # --- puissance entrante ------------------------------------------
    ax.annotate("", xy=(6.55, 0.55), xytext=(6.55, 2.05),
                arrowprops=dict(arrowstyle="-|>", lw=2.0, color=C_S, ls="--"), zorder=4)
    ax.text(6.85, 1.15, "$P_t=T\\,P_i$", color=C_S, fontsize=9, ha="left", va="center")

    # --- relations ----------------------------------------------------
    ax.text(5.0, -0.55,
            r"$r=\dfrac{\eta_2-\eta_1}{\eta_2+\eta_1}$      "
            r"$R=|r|^2$      $T=1-R$      "
            r"$\eta_i=\sqrt{\dfrac{j\omega\mu}{\sigma_i+j\omega\varepsilon_i}}$",
            ha="center", va="center", fontsize=9)
    return save(fig, "fig1_principe.png")


# ---------------------------------------------------------------------------
# Figure 2 : R(Phi) et T(Phi)
# ---------------------------------------------------------------------------
def fig_bilan(p):
    sw = illumination_sweep(p, n=600)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(sw["phi"], sw["R_pct"], color=C_R, lw=2, label="puissance reflechie  $R$")
    ax.plot(sw["phi"], sw["T_pct"], color=C_T, lw=2, label="puissance entrante  $T=1-R$")
    ax.plot(sw["phi"], sw["R_pct"] + sw["T_pct"], color="#555", lw=1, ls=":",
            label="$R+T$ (controle)")
    ax.set_xlabel("Eclairement $\\Phi$  (mW/cm$^2$)")
    ax.set_ylabel("Proportion de puissance  (%)")
    ax.set_title("Puissance reflechie et puissance entrante en fonction de l'eclairement")
    ax.set_ylim(0, 105)
    ax.set_xlim(0, p.phi_max)
    ax.legend(loc="center right", frameon=False)

    for phi, col, lab in ((0.4, C_R, "etat 0"), (15.0, C_T, "etat 1")):
        b = power_budget(p.sigma_from_illumination(phi), p)
        ax.plot([phi], [b["R_pct"]], "o", color=col, mec="white", ms=6, zorder=5)
        ax.axvline(phi, color=col, ls="--", lw=0.8, alpha=0.6)
        ax.annotate(f"{lab} : {b['R_pct']:.1f} %", xy=(phi, b["R_pct"]),
                    xytext=(6, -16 if phi < 1 else 8), textcoords="offset points",
                    fontsize=8, color=col)
    return save(fig, "fig2_bilan_puissance.png")


# ---------------------------------------------------------------------------
# Figure 3 : conductivite et impedance
# ---------------------------------------------------------------------------
def fig_sigma_eta(p):
    sw = illumination_sweep(p, n=600)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.2))

    ax1.plot(sw["phi"], sw["sigma"], color=C_S, lw=2)
    ax1.set_yscale("log")
    ax1.set_xlabel("Eclairement $\\Phi$  (mW/cm$^2$)")
    ax1.set_ylabel("Conductivite $\\sigma$  (S/m)")
    ax1.set_title("Photoconductivite")
    ax1.set_xlim(0, p.phi_max)
    ax1.axhline(p.omega * p.eps_complex, color="#888", ls="--", lw=1)
    ax1.text(9.5, p.omega * p.eps_complex * 1.35,
             "$\\omega\\varepsilon_0\\varepsilon_r \\approx 26{,}5$ S/m", fontsize=7.5, color="#666")

    eta2 = np.sqrt(1j * p.omega * p.mu / (sw["sigma"] + 1j * p.omega * p.eps_complex))
    ax2.plot(sw["phi"], np.abs(eta2), color="#333", lw=2, label="module $|\\eta_2|$")
    ax2.set_xlabel("Eclairement $\\Phi$  (mW/cm$^2$)")
    ax2.set_ylabel("Impedance d'onde  ($\\Omega$)")
    ax2.set_title("Impedance du silicium")
    ax2.set_xlim(0, p.phi_max)
    ax2b = ax2.twinx()
    ax2b.plot(sw["phi"], np.degrees(np.angle(eta2)), color="#e67e22", lw=1.4,
              label="phase de $\\eta_2$")
    ax2b.set_ylabel("Phase  ($^\\circ$)", color="#e67e22")
    ax2b.tick_params(axis="y", colors="#e67e22")
    ax2b.grid(False)
    ax2b.set_ylim(0, 50)
    ax2.axhline(376.7, color="#999", ls=":", lw=1)
    ax2.text(p.phi_max * 0.35, 320, "$\\eta_0 = 377\\ \\Omega$ (air)", fontsize=7.5, color="#777")
    fig.tight_layout()
    return save(fig, "fig3_sigma_impedance.png")


# ---------------------------------------------------------------------------
# Figure 4 : modulation du message 10110010
# ---------------------------------------------------------------------------
def fig_modulation(p, bits="10110010", phi0=0.4, phi1=15.0, tbit=1e-3):
    m = simulate_message(bits, phi0, phi1, tbit, p)
    t = m["t"] * 1e3
    fig, axes = plt.subplots(3, 1, figsize=(6.6, 5.6), sharex=True)
    ax1, ax2, ax3 = axes

    lv = np.array([int(b) for b in bits], dtype=float)
    idx = np.minimum((m["t"] / m["t_bit"]).astype(int), len(bits) - 1)
    ax1.step(t, lv[idx], where="post", color="#333", lw=1.4)
    ax1.fill_between(t, lv[idx], step="post", color="#333", alpha=0.10)
    for i, b in enumerate(bits):
        ax1.text((i + 0.5) * tbit * 1e3, 0.5, b, ha="center", va="center",
                 fontsize=11, fontweight="bold", color="#111" if b == "1" else "#888")
    ax1.set_ylabel("Bit")
    ax1.set_yticks([0, 1])
    ax1.set_ylim(-0.2, 1.2)
    ax1.set_title("Message binaire transmis par la lumiere : $%s$" % bits)

    ax2.step(t, m["phi"], where="post", color=C_P, lw=1.6)
    ax2.fill_between(t, m["phi"], step="post", color=C_P, alpha=0.10)
    ax2.set_ylabel("$\\Phi$  (mW/cm$^2$)")
    ax2.set_ylim(0, phi1 * 1.25)

    ax3.step(t, 100 * m["R"], where="post", color=C_R, lw=1.8, label="reflechie $P_r$")
    ax3.step(t, 100 * m["T"], where="post", color=C_T, lw=1.2, ls="--", label="entrante $P_t$")
    ax3.set_ylabel("Puissance  (%)")
    ax3.set_xlabel("Temps  (ms)   [1 bit = %.1f ms]" % (tbit * 1e3))
    ax3.set_ylim(0, 105)
    ax3.set_xlim(0, len(bits) * tbit * 1e3)
    ax3.legend(loc="lower left", frameon=False, ncol=2)

    for ax in axes:
        for i in range(1, len(bits)):
            ax.axvline(i * tbit * 1e3, color="#bbb", lw=0.6)
    fig.tight_layout()
    return save(fig, "fig4_modulation.png")


# ---------------------------------------------------------------------------
# Figure 5 : incidence oblique TE / TM
# ---------------------------------------------------------------------------
def fig_oblique(p, phi0=0.4, phi1=15.0):
    th = np.linspace(0.0, 89.0, 400)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for phi, ls, tag in ((phi0, "-", "obscurite"), (phi1, "--", "eclaire")):
        s = p.sigma_from_illumination(phi)
        _, Rte, _ = reflection_oblique_coefficient(s, th, "TE", p)
        _, Rtm, _ = reflection_oblique_coefficient(s, th, "TM", p)
        ax.plot(th, 100 * np.asarray(Rte), color=C_T, ls=ls, lw=1.8,
                label="TE, " + tag)
        ax.plot(th, 100 * np.asarray(Rtm), color=C_R, ls=ls, lw=1.8,
                label="TM, " + tag)
    ax.set_xlabel("Angle d'incidence  $\\theta_i$  ($^\\circ$)")
    ax.set_ylabel("Puissance reflechie  $R$  (%)")
    ax.set_title("Reflectance TE / TM : effet de l'angle et de l'eclairage")
    ax.set_xlim(0, 90)
    ax.set_ylim(0, 105)
    ax.axvline(80.4, color="#888", ls=":", lw=1)
    ax.text(82.5, 34, "quasi-Brewster\n$\\approx 80^\\circ$", fontsize=7.5, color="#666")
    ax.legend(loc="lower left", frameon=False, fontsize=7.5, ncol=2)
    return save(fig, "fig5_oblique_te_tm.png")


# ---------------------------------------------------------------------------
# Figure 6 : limite du modele homogene (couche photo-conductrice mince)
# ---------------------------------------------------------------------------
def fig_thin_layer(p, sigma_work=122.0):
    from physics import power_budget_thin_layer
    sig = np.logspace(0, 3, 200)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))

    for t_um, ls, col in ((10, ":", "#8e44ad"), (50, "--", "#2980b9"),
                          (200, "-.", "#16a085")):
        R = [100 * power_budget_thin_layer(s, t_um * 1e-6, p)["R"] for s in sig]
        ax.plot(sig, R, ls=ls, lw=1.6, color=col,
                label="couche illuminee : %.0f $\\mu$m" % t_um)

    R_bulk = [100 * power_budget(s, p)["R"] for s in sig]
    ax.plot(sig, R_bulk, "-", lw=2.2, color=C_R,
            label="modele homogene du sujet (semi-infini)")

    ax.axhline(100 * power_budget(p.sigma_dark, p)["R"], color="#999", lw=0.9, ls="-")
    ax.text(1.05, 27.2, "niveau obscurite  (30,3 %)", fontsize=7.5, color="#777",
            va="center")

    ax.axvline(sigma_work, color="#555", lw=0.8, ls=":")
    ax.text(sigma_work * 0.94, 84, "etat 1 : $\\sigma = 122$ S/m", fontsize=7.5,
            color="#555", ha="right", va="top")

    ax.set_xscale("log")
    ax.set_xlabel("Conductivite de la couche eclairee  $\\sigma$  (S/m)")
    ax.set_ylabel("Puissance reflechie  $R$  (%)")
    ax.set_title("Limite du modele homogene : influence de l'epaisseur illuminee")
    ax.set_ylim(25, 86)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2,
              frameon=False, fontsize=7.5)
    return save(fig, "fig6_couche_mince.png")


# ---------------------------------------------------------------------------
def main():
    p = MaterialParams()
    print("Figures du rapport :")
    fig_schema()
    fig_bilan(p)
    fig_sigma_eta(p)
    fig_modulation(p)
    fig_oblique(p)
    fig_thin_layer(p)

    print("\nTableau de valeurs (a reporter dans le rapport) :")
    print(f"{'Phi':>6} {'sigma':>9} {'|eta2|':>9} {'arg':>7} {'|r|':>7} {'R%':>7} {'T%':>7} {'R+T':>7}")
    for row in comparison_table(p):
        print(f"{row['phi']:6.1f} {row['sigma']:9.2f} {row['eta_mod']:9.2f} "
              f"{row['eta_phase']:7.2f} {row['r_mod']:7.4f} {row['R_pct']:7.2f} "
              f"{row['T_pct']:7.2f} {row['sum_pct']:7.2f}")

    b_dark = power_budget(p.sigma_from_illumination(0.0), p)
    b_lit = power_budget(p.sigma_from_illumination(15.0), p)
    print(f"\nObscurite : R = {b_dark['R_pct']:.2f} %, T = {b_dark['T_pct']:.2f} %, "
          f"sigma = {b_dark['sigma']:.2f} S/m, delta = {b_dark['skin_depth_um']:.0f} um")
    print(f"Eclaire 15 mW/cm2 : R = {b_lit['R_pct']:.2f} %, T = {b_lit['T_pct']:.2f} %, "
          f"sigma = {b_lit['sigma']:.2f} S/m, delta = {b_lit['skin_depth_um']:.0f} um")
    print(f"Contraste : {b_lit['R_pct'] - b_dark['R_pct']:.2f} points de %")
    print(f"Rapport des puissances reflechies : x{b_lit['R']/b_dark['R']:.2f}")
    print(f"Seuil de conduction omega*eps0*eps_r = {p.omega*p.eps_complex:.2f} S/m")
    print(f"Sensibilite photoconductive S = {p.sensitivity:.3f} S/m par mW/cm2")

    from physics import power_budget_thin_layer
    print("\nEffet de l'epaisseur reellement illuminee (sigma = 122 S/m) :")
    for t_um in (10, 17, 50, 100, 200, 500):
        b = power_budget_thin_layer(122.32, t_um * 1e-6, p)
        print(f"  t = {t_um:4.0f} um -> R = {b['R_pct']:5.2f} %   "
              f"(gain {b['R_pct'] - b_dark['R_pct']:+5.2f} points)")
    print(f"  modele homogene  -> R = {b_lit['R_pct']:5.2f} %   "
          f"(gain {b_lit['R_pct'] - b_dark['R_pct']:+5.2f} points)")
    print("\nOrdres de grandeur de la reponse : ")
    print(f"  temps de reponse photoconductive tau = {p.tau*1e3:.1f} ms "
          f"-> bande passante ~ {1/(2*np.pi*p.tau):.0f} Hz")


if __name__ == "__main__":
    main()
