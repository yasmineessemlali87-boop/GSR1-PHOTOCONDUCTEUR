import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from physics import (
    MaterialParams,
    power_budget,
    illumination_sweep,
    simulate_message,
    reflection_oblique_coefficient,
)

st.set_page_config(
    page_title="GSR1 - Commande optique de la réflexion",
    page_icon="🔬",
    layout="wide",
)

st.title("Commande optique de la réflexion")
st.subheader("Onde plane à 40 GHz sur silicium photoconducteur")
st.caption("Projet réalisé par : Yasmine Es-semlali et Zimba Kondwani")

p = MaterialParams()

st.sidebar.header("Paramètres de simulation")
phi = st.sidebar.slider(
    "Éclairement du matériau (mW/cm²)",
    min_value=0.0,
    max_value=float(p.phi_max),
    value=0.0,
    step=0.1,
)
phi0 = st.sidebar.number_input(
    "État 0 (mW/cm²)", min_value=0.0, max_value=float(p.phi_max),
    value=0.4, step=0.1
)
phi1 = st.sidebar.number_input(
    "État 1 (mW/cm²)", min_value=0.0, max_value=float(p.phi_max),
    value=12.0, step=0.1
)

sigma = p.sigma_from_illumination(phi)
b = power_budget(sigma, p)

st.header("1. Bilan de puissance")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Conductivité σ", f"{sigma:.4g} S/m")
c2.metric("Impédance |η₂|", f"{b['eta2_mod']:.1f} Ω")
c3.metric("Puissance réfléchie R", f"{b['R_pct']:.2f} %")
c4.metric("Puissance entrante T", f"{b['T_pct']:.2f} %")

st.progress(min(1.0, max(0.0, b["R"])), text=f"Réflexion : {b['R_pct']:.2f} %")
st.progress(min(1.0, max(0.0, b["T"])), text=f"Puissance entrant dans le matériau : {b['T_pct']:.2f} %")
st.success(f"Vérification énergétique : R + T = {b['R_pct'] + b['T_pct']:.2f} %")

sweep = illumination_sweep(p, n=300)
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(sweep["phi"], sweep["R_pct"], label="Puissance réfléchie R (%)")
ax.plot(sweep["phi"], sweep["T_pct"], label="Puissance entrante T (%)")
ax.axvline(phi, linestyle="--", alpha=0.7, label=f"Éclairement choisi : {phi:g}")
ax.set_xlabel("Éclairement (mW/cm²)")
ax.set_ylabel("Pourcentage de puissance (%)")
ax.set_title("Bilan de puissance en fonction de l'éclairement")
ax.set_ylim(0, 100)
ax.grid(True, alpha=0.3)
ax.legend()
st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.header("2. Comparaison obscurité / éclairage")
dark = power_budget(p.sigma_from_illumination(0.0), p)
bright = power_budget(p.sigma_from_illumination(p.phi_max), p)
st.dataframe(
    [
        {"Situation": "Obscurité", "Éclairement (mW/cm²)": 0.0,
         "Conductivité (S/m)": dark["sigma"], "Réflexion (%)": dark["R_pct"],
         "Puissance entrante (%)": dark["T_pct"]},
        {"Situation": "Éclairement maximal", "Éclairement (mW/cm²)": p.phi_max,
         "Conductivité (S/m)": bright["sigma"], "Réflexion (%)": bright["R_pct"],
         "Puissance entrante (%)": bright["T_pct"]},
    ],
    use_container_width=True,
    hide_index=True,
)

st.header("3. Modulation d'un message binaire")
message = st.text_input("Message binaire (0 et 1 uniquement)", value="10110010")
t_bit = st.number_input("Durée d'un bit (ms)", min_value=0.1, value=1.0, step=0.1)

if st.button("Lancer la modulation", type="primary"):
    if not message or any(ch not in "01" for ch in message):
        st.error("Le message doit contenir uniquement les caractères 0 et 1.")
    elif phi0 == phi1:
        st.error("Les niveaux lumineux de 0 et de 1 doivent être différents.")
    else:
        result = simulate_message(message, phi0, phi1, t_bit, p)
        fig1, ax1 = plt.subplots(figsize=(9, 3))
        ax1.step(result["t"], result["phi"], where="post")
        ax1.set_title(f"Éclairement appliqué — message {message}")
        ax1.set_xlabel("Temps (ms)")
        ax1.set_ylabel("Éclairement (mW/cm²)")
        ax1.grid(True, alpha=0.3)
        st.pyplot(fig1, use_container_width=True)
        plt.close(fig1)

        fig2, ax2 = plt.subplots(figsize=(9, 3))
        ax2.step(result["t"], result["R_pct"], where="post")
        ax2.set_title("Puissance réfléchie au cours du temps")
        ax2.set_xlabel("Temps (ms)")
        ax2.set_ylabel("Puissance réfléchie (%)")
        ax2.grid(True, alpha=0.3)
        st.pyplot(fig2, use_container_width=True)
        plt.close(fig2)

        st.write(f"**Réflexion pour l'état 0 :** {100*result['R_levels'][0]:.2f} %")
        st.write(f"**Réflexion pour l'état 1 :** {100*result['R_levels'][1]:.2f} %")

with st.expander("4. Incidence oblique (bonus)"):
    angle = st.slider("Angle d'incidence (degrés)", 0.0, 80.0, 30.0, 1.0)
    pol = st.selectbox("Polarisation", ["TE", "TM"])
    r_ob, R_ob, T_ob = reflection_oblique_coefficient(sigma, angle, pol, p)
    st.write(f"Réflexion : {100*float(np.asarray(R_ob)):.2f} %")
    st.write(f"Puissance entrante : {100*float(np.asarray(T_ob)):.2f} %")

st.caption(
    "Modèle numérique : silicium homogène et semi-infini, incidence normale pour les parties principales. "
    "La puissance entrante T = 1 − R pénètre dans le matériau et y est progressivement absorbée ; "
    "elle ne représente pas une puissance transmise à travers une face arrière."
)
