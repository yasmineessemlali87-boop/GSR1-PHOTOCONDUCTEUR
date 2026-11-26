# -*- coding: utf-8 -*-
"""
GSR1 - Controle de la reflexion d'une onde electromagnetique par la lumiere
===========================================================================

Modele physique du projet.

Une onde plane, a incidence normale (ou oblique en bonus), arrive sur une
interface air / silicium. Le silicium est un milieu absorbant, homogene,
semi-infini (face arriere negligee). Sa conductivite depend de l'eclairement :

        sigma(Phi) = sigma_obscurite + Delta_sigma(Phi)

Le coefficient de reflexion se calcule a partir des impedances d'onde
complexes (coefficients de Fresnel) :

        eta_i = sqrt( j*omega*mu / (sigma_i + j*omega*epsilon_i) )
        r     = (eta_2 - eta_1) / (eta_2 + eta_1)
        R     = |r|^2                         (fraction de puissance reflechie)
        T     = 1 - R                         (fraction de puissance entrant)

Toute l'energie qui n'est pas reflechie penetre dans le materiau : elle y est
progressivement absorbee (effet de peau). Il n'y a PAS de face arriere, donc
T n'est pas une puissance qui ressort.

Aucune dependance autre que numpy n'est necessaire.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
import numpy as np

# ---------------------------------------------------------------------------
# Constantes physiques (SI)
# ---------------------------------------------------------------------------
C0 = 299_792_458.0                # m/s
MU0 = 4.0e-7 * np.pi              # H/m
EPS0 = 8.854_187_812_8e-12        # F/m
ETA0 = np.sqrt(MU0 / EPS0)        # 376.730 ohm
Q_E = 1.602_176_634e-19           # C
H_PLANCK = 6.626_070_15e-34       # J.s
HC = H_PLANCK * C0                # J.m


# ---------------------------------------------------------------------------
# Parametres du modele (les "donnees de la fiche technique")
# ---------------------------------------------------------------------------
@dataclass
class MaterialParams:
    """Parametres physiques du silicium et de l'eclairage."""

    f: float = 40.0e9            # frequence de l'onde EM (Hz)  -> 40 GHz
    eps_r: float = 11.9          # permittivite relative du Si (bande millimetrique)
    mu_r: float = 1.0            # permeabilite relative
    sigma_dark: float = 1.0e-3   # conductivite a l'obscurite (S/m), Si haute resistivite

    # --- photoconductivite (modele lineaire, faible injection) ---
    tau: float = 2.0e-3          # duree de vie des porteurs (s)
    d_active: float = 200.0e-6   # epaisseur de la zone active (m)
    lambda_opt: float = 850.0e-9 # longueur d'onde de la lumiere (m)
    r_opt: float = 0.35          # reflectivite optique du Si a 850 nm
    mu_n: float = 0.135          # mobilite electrons (m^2/V/s)
    mu_p: float = 0.048          # mobilite trous (m^2/V/s)

    # --- plage de l'eclairement dans l'interface (mW/cm^2) ---
    phi_max: float = 25.0

    def __post_init__(self) -> None:
        if self.f <= 0:
            raise ValueError("frequence invalide")
        if self.eps_r <= 0:
            raise ValueError("permittivite invalide")
        if self.phi_max <= 0:
            raise ValueError("eclairement maximal invalide")

    # -- grandeurs derivees -------------------------------------------------
    @property
    def omega(self) -> float:
        return 2.0 * np.pi * self.f

    @property
    def eps_complex(self) -> complex:
        """Permittivite absolue du silicium : eps0 * eps_r (sans pertes)."""
        return EPS0 * self.eps_r

    @property
    def mu(self) -> float:
        return MU0 * self.mu_r

    @property
    def wavelength(self) -> float:
        """Longueur d'onde dans le vide (m)."""
        return C0 / self.f

    @property
    def sensitivity(self) -> float:
        """
        Photoconductivite par unite d'eclairement, en S/m par mW/cm^2.

        Modele de faible injection, regime permanent :
            Delta_sigma = q (mu_n + mu_p) * Delta_n
            Delta_n     = G * tau / d_active
            G           = (1 - R_opt) * Phi * lambda / (h c)
        """
        phi_si = 10.0  # 1 mW/cm^2 = 10 W/m^2
        g_per_watt = (1.0 - self.r_opt) * self.lambda_opt / HC      # paires/m^3/s par W/m^2
        return Q_E * (self.mu_n + self.mu_p) * self.tau / self.d_active * g_per_watt * phi_si

    @property
    def sigma_max(self) -> float:
        return self.sigma_from_illumination(self.phi_max)

    # -- loi d'eclairage ----------------------------------------------------
    def sigma_from_illumination(self, phi_mw_cm2) -> np.ndarray | float:
        """sigma(Phi) = sigma_obscurite + S * Phi  (Phi en mW/cm^2)."""
        phi = np.asarray(phi_mw_cm2, dtype=float)
        sigma = self.sigma_dark + self.sensitivity * np.clip(phi, 0.0, None)
        return float(sigma) if np.isscalar(phi_mw_cm2) or sigma.ndim == 0 else sigma

    def sigma_from_illumination_saturating(self, phi_mw_cm2, phi_sat: float | None = None):
        """
        Variante avec saturation (forte injection / recombinaison augmentee).
        Utilisee uniquement dans la discussion des limites.
        """
        if phi_sat is None:
            phi_sat = 0.5 * self.phi_max
        phi = np.clip(np.asarray(phi_mw_cm2, dtype=float), 0.0, None)
        return self.sigma_dark + self.sensitivity * phi_sat * (phi / (phi + phi_sat))

    def illumination_from_sigma(self, sigma) -> np.ndarray | float:
        """Inverse de la loi lineaire (utile pour les curseurs)."""
        phi = (np.asarray(sigma, dtype=float) - self.sigma_dark) / self.sensitivity
        return float(phi) if np.ndim(phi) == 0 else np.clip(phi, 0.0, None)


# ---------------------------------------------------------------------------
# Impedance d'onde complexe
# ---------------------------------------------------------------------------
def medium_impedance(sigma, p: MaterialParams) -> complex:
    """
    Impedance d'onde complexe d'un milieu conducteur :
        eta = sqrt( j*omega*mu / (sigma + j*omega*eps) )
    sigma peut etre un scalaire ou un tableau numpy.
    """
    w = p.omega
    S = np.asarray(sigma, dtype=complex)
    eta = np.sqrt(1j * w * p.mu / (S + 1j * w * p.eps_complex))
    return eta if np.ndim(eta) else complex(eta)


def air_impedance(p: MaterialParams) -> float:
    return float(np.sqrt(p.mu / EPS0))


def skin_depth(sigma, p: MaterialParams):
    """
    Longueur d'attenuation en amplitude dans le materiau : 1 / Re(gamma),
    avec gamma = sqrt( j*omega*mu*(sigma + j*omega*eps) ).

    Dans la limite bon conducteur (sigma >> omega*eps), on retrouve la
    profondeur de peau classique sqrt(2 / (omega*mu*sigma)).
    Dans la limite dielectrique (sigma << omega*eps), elle devient tres grande :
    le materiau est quasi transparent.
    """
    w = p.omega
    S = np.asarray(sigma, dtype=float)
    gamma = np.sqrt(1j * w * p.mu * (S + 1j * w * p.eps_complex))
    re = np.real(gamma)
    with np.errstate(divide="ignore"):
        delta = np.where(re > 0, 1.0 / re, np.inf)
    return float(delta) if np.ndim(delta) == 0 else delta


# ---------------------------------------------------------------------------
# Coefficients de Fresnel
# ---------------------------------------------------------------------------
def reflection_coefficient_normal(sigma, p: MaterialParams):
    """Coefficient de reflexion complexe r a incidence normale."""
    eta1 = air_impedance(p)
    eta2 = medium_impedance(sigma, p)
    r = (eta2 - eta1) / (eta2 + eta1)
    return r


def power_budget(sigma, p: MaterialParams) -> dict:
    """
    Bilan de puissance a incidence normale.
    R = |r|^2 ; T = 1 - R ; controle R + T = 1.
    """
    eta1 = air_impedance(p)
    eta2 = medium_impedance(sigma, p)
    r = (eta2 - eta1) / (eta2 + eta1)
    R = float(np.abs(r) ** 2)
    return {
        "sigma": float(np.real(sigma)),
        "eta1": eta1,
        "eta2": eta2,
        "eta2_mod": float(np.abs(eta2)),
        "eta2_phase_deg": float(np.degrees(np.angle(eta2))),
        "r": complex(r),
        "r_mod": float(np.abs(r)),
        "r_phase_deg": float(np.degrees(np.angle(r))),
        "R": R,
        "T": 1.0 - R,
        "R_pct": 100.0 * R,
        "T_pct": 100.0 * (1.0 - R),
        "skin_depth_um": 1e6 * float(skin_depth(sigma, p)),
    }


def reflection_oblique_coefficient(sigma, theta_deg, pol: str, p: MaterialParams):
    """
    Coefficients de Fresnel en incidence oblique, milieu 2 absorbant.

    k_z,i = k0 * sqrt( eps_r,i - sin^2(theta_i) )      (mu = mu0)
    TE : r = (kz1 - kz2) / (kz1 + kz2)
    TM : r = (eps2*kz1 - eps1*kz2) / (eps2*kz1 + eps1*kz2)

    A incidence normale les deux formules redonnent (eta2-eta1)/(eta2+eta1).
    Retourne (r, R, T) avec T = 1 - R = fraction de puissance entrant.
    """
    th = np.radians(np.asarray(theta_deg, dtype=float))
    k0 = p.omega / C0
    sin_i = np.sin(th)

    eps1 = EPS0 * 1.0
    eps2 = p.eps_complex + 1j * np.real(sigma) / p.omega   # eps complexe equivalent

    kz1 = k0 * np.sqrt(eps1 / EPS0 - sin_i**2)             # = k0*cos(theta_i)
    kz2 = k0 * np.sqrt(eps2 / EPS0 - sin_i**2)

    if pol.upper() == "TE":
        r = (kz1 - kz2) / (kz1 + kz2)
    elif pol.upper() == "TM":
        r = (eps2 * kz1 - eps1 * kz2) / (eps2 * kz1 + eps1 * kz2)
    else:
        raise ValueError("pol doit valoir 'TE' ou 'TM'")

    R = np.abs(r) ** 2
    return r, R, 1.0 - R


def power_budget_oblique(sigma, theta_deg, pol: str, p: MaterialParams) -> dict:
    r, R, T = reflection_oblique_coefficient(sigma, theta_deg, pol, p)
    return {
        "theta_deg": np.asarray(theta_deg, dtype=float),
        "r": r,
        "R": np.asarray(R, dtype=float),
        "T": np.asarray(T, dtype=float),
        "R_pct": 100.0 * np.asarray(R, dtype=float),
        "T_pct": 100.0 * np.asarray(T, dtype=float),
    }


# ---------------------------------------------------------------------------
# Courbes et comparaisons
# ---------------------------------------------------------------------------
def illumination_sweep(p: MaterialParams, n: int = 400, phi_max: float | None = None) -> dict:
    """Courbes R(Phi) et T(Phi) sur toute la plage d'eclairement."""
    if phi_max is None:
        phi_max = p.phi_max
    phi = np.linspace(0.0, phi_max, n)
    sigma = np.asarray(p.sigma_from_illumination(phi), dtype=float)
    eta1 = air_impedance(p)
    eta2 = np.asarray(medium_impedance(sigma, p), dtype=complex)
    r = (eta2 - eta1) / (eta2 + eta1)
    R = np.abs(r) ** 2
    return {
        "phi": phi,
        "sigma": sigma,
        "r": r,
        "R": R,
        "T": 1.0 - R,
        "R_pct": 100.0 * R,
        "T_pct": 100.0 * (1.0 - R),
    }


def optimize_levels(p: MaterialParams, n: int = 200, phi_min: float = 0.0) -> tuple[float, float]:
    """
    Cherche le couple (Phi0, Phi1) qui maximise |R(Phi1) - R(Phi0)|.
    Comme R est monotone croissante en Phi sur la plage utile, l'optimum est
    aux deux bornes ; on le verifie numeriquement pour rester rigoureux.
    """
    phi = np.linspace(phi_min, p.phi_max, n)
    cur = illumination_sweep(p, n=n, phi_max=p.phi_max)
    R = cur["R"]
    i_max = int(np.argmax(R))
    i_min = int(np.argmin(R))
    return float(phi[i_min]), float(phi[i_max])


def simulate_message(bits: str, phi0: float, phi1: float, t_bit: float,
                     p: MaterialParams, samples_per_bit: int = 60) -> dict:
    """
    Simule un message binaire : le bit 0 applique Phi0, le bit 1 applique Phi1.
    Les transitions sont supposees instantanees (effets transitoires negliges).

    Retourne t, phi, sigma, R, T, P_ref (normalisee a 1 W incidente).
    """
    clean = "".join(ch for ch in str(bits) if ch in "01")
    if not clean:
        raise ValueError("message binaire vide")

    levels = np.array([phi0 if b == "0" else phi1 for b in clean], dtype=float)
    n = len(clean)
    t = np.linspace(0.0, n * t_bit, n * samples_per_bit + 1)
    phi = levels[np.minimum((t / t_bit).astype(int), n - 1)]
    sigma = np.asarray(p.sigma_from_illumination(phi), dtype=float)
    eta1 = air_impedance(p)
    eta2 = np.asarray(medium_impedance(sigma, p), dtype=complex)
    r = (eta2 - eta1) / (eta2 + eta1)
    R = np.abs(r) ** 2
    T = 1.0 - R

    # centres de bits pour l'affichage
    t_centers = (np.arange(n) + 0.5) * t_bit

    return {
        "bits": clean,
        "t": t,
        "phi": phi,
        "sigma": sigma,
        "R": R,
        "T": T,
        "R_pct": 100.0 * R,
        "P_ref": R,               # pour 1 W incidente
        "P_ent": T,
        "t_bit": t_bit,
        "n_bits": n,
        "t_centers": t_centers,
        "phi_levels": np.array([phi0, phi1], dtype=float),
        "R_levels": np.array([power_budget(p.sigma_from_illumination(phi0), p)["R"],
                              power_budget(p.sigma_from_illumination(phi1), p)["R"]]),
    }


# ---------------------------------------------------------------------------
# Modele bicouche : couche photo-conductrice mince sur substrat non eclaire
# ---------------------------------------------------------------------------
def propagation_constant(sigma, p: MaterialParams) -> complex:
    """Constante de propagation complexe gamma = sqrt(j*w*mu*(sigma+j*w*eps))."""
    w = p.omega
    return complex(np.sqrt(1j * w * p.mu * (complex(sigma) + 1j * w * p.eps_complex)))


def input_impedance(sigma_layer, t_layer, z_load, p: MaterialParams) -> complex:
    """
    Impedance ramenee a l'entree d'une couche d'epaisseur t, terminee par z_load
    (ligne de transmission equivalente en incidence normale) :

        Z_in = eta * (Z_L + eta*tanh(gamma*t)) / (eta + Z_L*tanh(gamma*t))

    Si la couche est epaisse devant la profondeur de peau, on retrouve eta ;
    si elle est tres mince, on retrouve Z_L.
    """
    eta = medium_impedance(sigma_layer, p)
    g = propagation_constant(sigma_layer, p)
    th = np.tanh(g * float(t_layer))
    return complex(eta * (z_load + eta * th) / (eta + z_load * th))


def power_budget_thin_layer(sigma_layer: float, t_layer: float, p: MaterialParams,
                            sigma_substrate: float | None = None) -> dict:
    """
    Bilan de puissance pour une couche photo-conductrice d'epaisseur t_layer
    deposee sur un substrat semi-infini non eclaire.

    Sert a discuter la validite du modele homogene du sujet : si la lumiere
    n'est absorbee que sur quelques micrometres, la conductivite n'est pas
    uniforme sur la profondeur de peau et l'effet reel est plus faible.
    """
    if sigma_substrate is None:
        sigma_substrate = p.sigma_dark
    eta0 = air_impedance(p)
    z_load = medium_impedance(sigma_substrate, p)
    z_in = input_impedance(sigma_layer, t_layer, z_load, p)
    r = (z_in - eta0) / (z_in + eta0)
    R = float(np.abs(r) ** 2)
    return {
        "sigma_layer": float(sigma_layer),
        "t_layer_um": 1e6 * float(t_layer),
        "Z_in": z_in,
        "r": complex(r),
        "R": R,
        "T": 1.0 - R,
        "R_pct": 100.0 * R,
        "T_pct": 100.0 * (1.0 - R),
    }


def optical_absorption_depth(lambda_m: float, alpha_per_m: float) -> float:
    """Profondeur d'absorption optique 1/alpha (m) pour une longueur d'onde donnee."""
    if alpha_per_m <= 0:
        raise ValueError("alpha doit etre positif")
    return 1.0 / alpha_per_m


def comparison_table(p: MaterialParams, phis=None) -> list[dict]:
    """Tableau de valeurs pour le rapport (obscurite -> plein eclairement)."""
    if phis is None:
        phis = [0.0, 1.0, 2.5, 5.0, 10.0, 15.0, 20.0, 25.0]
    rows = []
    for phi in phis:
        sigma = p.sigma_from_illumination(phi)
        b = power_budget(sigma, p)
        rows.append({
            "phi": float(phi),
            "sigma": sigma,
            "eta_mod": b["eta2_mod"],
            "eta_phase": b["eta2_phase_deg"],
            "r_mod": b["r_mod"],
            "r_phase": b["r_phase_deg"],
            "R_pct": b["R_pct"],
            "T_pct": b["T_pct"],
            "sum_pct": b["R_pct"] + b["T_pct"],
        })
    return rows


def params_snapshot(p: MaterialParams) -> dict:
    d = asdict(p)
    d.update({
        "omega": p.omega,
        "wavelength_mm": 1e3 * p.wavelength,
        "sensitivity_S_per_mWcm2": p.sensitivity,
        "sigma_max": p.sigma_max,
        "eta0": ETA0,
    })
    return d


# ---------------------------------------------------------------------------
# Autotest : verifications du modele (a lancer avec  python physics.py)
# ---------------------------------------------------------------------------
def _selftest() -> None:
    p = MaterialParams()

    # 1. coherence des unites
    assert abs(p.sensitivity - 8.15) < 0.15, p.sensitivity
    assert abs(p.wavelength * 1e3 - 7.4948) < 1e-3

    # 2. bilan de puissance : R + T = 1 exactement
    for phi in (0.0, 0.4, 3.0, 12.0, 25.0):
        b = power_budget(p.sigma_from_illumination(phi), p)
        assert abs(b["R"] + b["T"] - 1.0) < 1e-12

    # 3. limite non conductrice -> Fresnel dielectrique reel
    b_dark = power_budget(0.0, p)
    n_si = np.sqrt(p.eps_r)
    R_th = ((1.0 - n_si) / (1.0 + n_si)) ** 2
    assert abs(b_dark["R"] - R_th) < 1e-5, (b_dark["R"], R_th)

    # 4. R croit avec la conductivite
    R_prev = 0.0
    for s in (1e-4, 1e-2, 1.0, 10.0, 100.0, 1000.0):
        R = power_budget(s, p)["R"]
        assert R > R_prev - 1e-12, (s, R, R_prev)
        R_prev = R

    # 5. limite bon conducteur -> R -> 1
    assert power_budget(1e8, p)["R"] > 0.9995

    # 6. incidence oblique : TE et TM coincident a 0 degre
    r_te, R_te, T_te = reflection_oblique_coefficient(50.0, 0.0, "TE", p)
    r_tm, R_tm, T_tm = reflection_oblique_coefficient(50.0, 0.0, "TM", p)
    b = power_budget(50.0, p)
    assert abs(R_te - b["R"]) < 1e-9 and abs(R_tm - b["R"]) < 1e-9

    # 7. incidence rasante : R -> 1 en TE comme en TM
    _, R_te85, _ = reflection_oblique_coefficient(50.0, 89.99, "TE", p)
    _, R_tm85, _ = reflection_oblique_coefficient(50.0, 89.99, "TM", p)
    assert R_te85 > 0.99 and R_tm85 > 0.99

    # 8. message : nombre de bits, valeurs extremes
    msg = simulate_message("10110010", 0.5, 15.0, 1e-3, p)
    assert msg["n_bits"] == 8
    assert abs(msg["R"].max() - msg["R_levels"][1]) < 1e-9
    assert abs(msg["R"].min() - msg["R_levels"][0]) < 1e-9  # Phi1 > Phi0 donc R max sur les 1

    # 9. inversion de la loi d'eclairage
    for phi in (0.0, 4.0, 17.5):
        assert abs(p.illumination_from_sigma(p.sigma_from_illumination(phi)) - phi) < 1e-9

    # 10. profondeur de peau decroissante avec sigma
    assert skin_depth(100.0, p) < skin_depth(1.0, p)

    # 11. modele bicouche : limites asymptotiques
    b_bulk = power_budget(100.0, p)
    b_thick = power_budget_thin_layer(100.0, 0.02, p)      # 20 mm >> peau
    assert abs(b_thick["R"] - b_bulk["R"]) < 5e-3, (b_thick["R"], b_bulk["R"])
    b_zero = power_budget_thin_layer(100.0, 1e-12, p)      # couche nulle -> substrat
    assert abs(b_zero["R"] - power_budget(p.sigma_dark, p)["R"]) < 1e-6

    # 12. une couche mince modifie beaucoup moins R que le modele homogene
    b_thin = power_budget_thin_layer(122.0, 1e-5, p)
    assert b_thin["R"] < power_budget(122.0, p)["R"]

    print("physics.py : tous les tests passent.")
    print(f"  R(obscurite) = {100 * power_budget(p.sigma_dark, p)['R']:.2f} %  "
          f"(theorie dielectrique {100 * R_th:.2f} %)")
    print(f"  R(Phi max)   = {100 * power_budget(p.sigma_max, p)['R']:.2f} %  "
          f"(sigma = {p.sigma_max:.1f} S/m)")
    print(f"  Sensibilite  = {p.sensitivity:.3f} S/m par mW/cm2")


if __name__ == "__main__":
    _selftest()
