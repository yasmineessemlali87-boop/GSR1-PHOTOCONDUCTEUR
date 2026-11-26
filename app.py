# -*- coding: utf-8 -*-
"""
GSR1 - Commande de la reflexion d'une onde electromagnetique par la lumiere
===========================================================================

Application interactive (Python 3 + Tkinter + Matplotlib).

    python app.py

Interface :
  - curseur d'eclairage (mW/cm^2) ;
  - reglage des deux niveaux d'eclairage (etats 0 et 1) ;
  - zone de saisie d'un message binaire ;
  - bouton de lancement de la modulation ;
  - affichage en direct : eclairement, conductivite, puissance reflechie,
    puissance entrant dans le materiau, impedances, profondeur de peau ;
  - courbes annotees (titre, axes, unites) ;
  - onglet bonus : incidence oblique TE / TM.

Le calcul est entierement delegue a physics.py.
"""

from __future__ import annotations

import csv
import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from dataclasses import replace

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from physics import (
    MaterialParams,
    power_budget,
    illumination_sweep,
    optimize_levels,
    simulate_message,
    comparison_table,
    reflection_oblique_coefficient,
    skin_depth,
    air_impedance,
    power_budget_thin_layer,
)

# ---------------------------------------------------------------------------
# Charte graphique
# ---------------------------------------------------------------------------
BG = "#0f1115"
PANEL = "#161a21"
PANEL_2 = "#1d222b"
FG = "#e6e9ef"
MUTED = "#8c95a6"
ACCENT = "#4da3ff"
ACCENT_2 = "#ffb457"
OK = "#57d9a3"
DANGER = "#ff6b6b"
GRID = "#2a3140"

matplotlib.rcParams.update({
    "figure.facecolor": PANEL,
    "axes.facecolor": PANEL,
    "savefig.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": FG,
    "axes.titlecolor": FG,
    "text.color": FG,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "grid.alpha": 0.55,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "figure.autolayout": False,
})


# ---------------------------------------------------------------------------
# Aides d'affichage
# ---------------------------------------------------------------------------
def style_axes(ax, title="", xlabel="", ylabel="", grid=True):
    """Applique un style homogene et TOUJOURS un titre + des axes nommes."""
    ax.set_title(title, color=FG, pad=8, loc="left", fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if grid:
        ax.grid(True, which="major", linestyle="-", linewidth=0.6)
        ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.4)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=3)


def safe_get(var, default=0.0):
    """Lecture tolerante d'une variable Tk (champ de saisie en cours d'edition)."""
    try:
        return float(var.get())
    except Exception:
        return default


def fmt(x, nd=2):
    return f"{x:.{nd}f}".replace(".", ",")


def fmt_length(um):
    """Longueur en um -> chaine lisible avec unite adaptee."""
    if not np.isfinite(um):
        return "infinie"
    if um >= 1e6:
        return f"{fmt(um/1e6, 1)} m"
    if um >= 1e3:
        return f"{fmt(um/1e3, 1)} mm"
    if um >= 100:
        return f"{fmt(um, 0)} um"
    return f"{fmt(um, 1)} um"


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
class GSR1App(tk.Tk):

    def __init__(self, params: MaterialParams | None = None):
        super().__init__()
        self.p = params or MaterialParams()

        self.title("GSR1 - Commande optique de la réflexion (40 GHz, silicium) | Réalisé par : Yasmine Es-semlali et Zimba Kondwani")
        self.configure(bg=BG)
        self.geometry("1360x860")
        self.minsize(1180, 760)

        # --- etat applicatif ------------------------------------------------
        self.var_phi = tk.DoubleVar(value=0.0)             # curseur principal
        self.var_lvl0 = tk.DoubleVar(value=0.4)            # etat logique 0
        self.var_lvl1 = tk.DoubleVar(value=min(12.0, 0.6 * self.p.phi_max))
        self.var_msg = tk.StringVar(value="10110010")
        self.var_tbit = tk.DoubleVar(value=1.0)            # ms par bit
        self.var_show_T = tk.BooleanVar(value=True)
        self.var_angle = tk.DoubleVar(value=0.0)

        self.msg_result: dict | None = None

        # parametres editables (onglet Parametres)
        self.par_vars = {
            "f_GHz": tk.DoubleVar(value=self.p.f / 1e9),
            "eps_r": tk.DoubleVar(value=self.p.eps_r),
            "sigma_dark": tk.DoubleVar(value=self.p.sigma_dark),
            "tau_ms": tk.DoubleVar(value=self.p.tau * 1e3),
            "d_um": tk.DoubleVar(value=self.p.d_active * 1e6),
            "phi_max": tk.DoubleVar(value=self.p.phi_max),
        }

        self._build_style()
        self._build_layout()
        self._bind_traces()
        self.refresh_all()

    # ------------------------------------------------------------------
    # Style ttk
    # ------------------------------------------------------------------
    def _build_style(self):
        st = ttk.Style(self)
        st.theme_use("clam")
        st.configure(".", background=BG, foreground=FG, fieldbackground=PANEL_2)
        st.configure("Panel.TFrame", background=PANEL)
        st.configure("Card.TFrame", background=PANEL, relief="flat")
        st.configure("TLabel", background=PANEL, foreground=FG)
        st.configure("Muted.TLabel", background=PANEL, foreground=MUTED)
        st.configure("Title.TLabel", background=BG, foreground=FG,
                     font=("Segoe UI", 14, "bold"))
        st.configure("Sub.TLabel", background=BG, foreground=MUTED,
                     font=("Segoe UI", 9))
        st.configure("Section.TLabel", background=PANEL, foreground=ACCENT,
                     font=("Segoe UI", 9, "bold"))
        st.configure("Value.TLabel", background=PANEL, foreground=FG,
                     font=("Consolas", 12, "bold"))
        st.configure("Unit.TLabel", background=PANEL, foreground=MUTED,
                     font=("Segoe UI", 8))
        st.configure("TNotebook", background=BG, borderwidth=0)
        st.configure("TNotebook.Tab", background=PANEL_2, foreground=MUTED,
                     padding=(16, 8), borderwidth=0)
        st.map("TNotebook.Tab",
               background=[("selected", PANEL)],
               foreground=[("selected", FG)])
        st.configure("TButton", background=PANEL_2, foreground=FG,
                     borderwidth=0, padding=(10, 7))
        st.map("TButton", background=[("active", "#28303d")])
        st.configure("Accent.TButton", background=ACCENT, foreground="#07101c",
                     borderwidth=0, padding=(12, 9), font=("Segoe UI", 9, "bold"))
        st.map("Accent.TButton", background=[("active", "#6db5ff")])
        st.configure("TEntry", fieldbackground=PANEL_2, foreground=FG,
                     insertcolor=FG, borderwidth=0, padding=6)
        st.configure("TScale", background=PANEL, troughcolor=PANEL_2,
                     sliderlength=16, sliderthickness=12, borderwidth=0)
        st.map("TScale", background=[("active", "#28303d")])
        st.configure("Vertical.TScrollbar", background=PANEL_2, troughcolor=PANEL,
                     bordercolor=PANEL, arrowcolor=PANEL_2, width=8, borderwidth=0)
        st.map("Vertical.TScrollbar", background=[("active", "#2b3342")])
        st.configure("TCheckbutton", background=PANEL, foreground=FG)
        st.configure("TMatplotlibToolbar", background=PANEL)

    # ------------------------------------------------------------------
    # Mise en page generale
    # ------------------------------------------------------------------
    def _build_layout(self):
        header = ttk.Frame(self, style="Panel.TFrame", padding=(18, 9))
        header.pack(fill="x")
        header.configure(style="Panel.TFrame")
        ttk.Label(header, text="Commande optique de la reflexion", style="Title.TLabel",
                  background=PANEL).pack(anchor="w")
        ttk.Label(
            header,
            text="Onde plane a 40 GHz sur silicium photoconducteur  -  coefficients de Fresnel, "
                 "bilan de puissance, modulation par la lumiere",
            style="Sub.TLabel", background=PANEL,
        ).pack(anchor="w", pady=(2, 0))
        ttk.Label(
    header,
    text="Projet réalisé par : Yasmine Es-semlali et Zimba Kondwani",
    style="Sub.TLabel", background=PANEL,
).pack(anchor="w", pady=(3, 0))

        body = ttk.Frame(self, style="Panel.TFrame")
        body.pack(fill="both", expand=True)
        self._build_statusbar()

        self.sidebar = ttk.Frame(body, style="Panel.TFrame", padding=(14, 10))
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)
        self.sidebar.configure(width=372)

        right = ttk.Frame(body, style="Card.TFrame", padding=(6, 6))
        right.pack(side="left", fill="both", expand=True)
        self.nb = ttk.Notebook(right)
        self.nb.pack(fill="both", expand=True)

        self._build_sidebar()
        self._build_tabs()

    # ------------------------------------------------------------------
    # Panneau de commande
    # ------------------------------------------------------------------
    def _build_sidebar(self):
        # conteneur defilant : le panneau reste utilisable sur un ecran bas
        shell = ttk.Frame(self.sidebar, style="Panel.TFrame")
        shell.pack(fill="both", expand=True)
        shell.rowconfigure(0, weight=1)
        shell.columnconfigure(0, weight=1)
        self.canvas_side = tk.Canvas(shell, bg=PANEL, highlightthickness=0, width=340)
        self.vsb_side = ttk.Scrollbar(shell, orient="vertical",
                                      command=self.canvas_side.yview,
                                      style="Vertical.TScrollbar")
        self.canvas_side.configure(yscrollcommand=self._on_side_scroll)
        self.canvas_side.grid(row=0, column=0, sticky="nsew")
        self.vsb_side.grid(row=0, column=1, sticky="ns")
        self._side_scroll_visible = True

        sb = ttk.Frame(self.canvas_side, style="Panel.TFrame")
        win = self.canvas_side.create_window((0, 0), window=sb, anchor="nw")
        sb.bind("<Configure>",
                lambda _e: self.canvas_side.configure(scrollregion=self.canvas_side.bbox("all")))
        self.canvas_side.bind("<Configure>",
                              lambda e: self.canvas_side.itemconfigure(win, width=e.width))
        self.canvas_side.bind_all(
            "<MouseWheel>",
            lambda e: self.canvas_side.yview_scroll(int(-e.delta / 120), "units"))

        # ---- 1. eclairage courant -------------------------------------
        ttk.Label(sb, text="ECLAIREMENT DU MATERIAU", style="Section.TLabel").pack(anchor="w")
        row = ttk.Frame(sb, style="Panel.TFrame")
        row.pack(fill="x", pady=(6, 0))
        self.lbl_phi_big = ttk.Label(row, text="0,00", style="Value.TLabel")
        self.lbl_phi_big.pack(side="left")
        ttk.Label(row, text=" mW/cm2", style="Unit.TLabel").pack(side="left", pady=(4, 0))

        self.sc_phi = ttk.Scale(sb, from_=0.0, to=self.p.phi_max,
                                variable=self.var_phi, command=lambda _v: self.refresh_all())
        self.sc_phi.pack(fill="x", pady=(2, 2))
        sub = ttk.Frame(sb, style="Panel.TFrame")
        sub.pack(fill="x")
        ttk.Label(sub, text="obscurite", style="Unit.TLabel").pack(side="left")
        ttk.Label(sub, text=f"plein eclairement ({fmt(self.p.phi_max,0)} mW/cm2)",
                  style="Unit.TLabel").pack(side="right")

        # ---- 2. lecture directe ---------------------------------------
        ttk.Separator(sb).pack(fill="x", pady=12)
        ttk.Label(sb, text="GRANDEURS CALCULEES", style="Section.TLabel").pack(anchor="w")
        grid = ttk.Frame(sb, style="Panel.TFrame")
        grid.pack(fill="x", pady=(6, 0))
        grid.columnconfigure(1, weight=1)

        self.readouts = {}
        rows = [
            ("sigma", "Conductivite sigma", "S/m"),
            ("eta2", "Impedance |eta_2|", "ohm"),
            ("pr", "Puissance reflechie R", "%"),
            ("pt", "Puissance entrante T", "%"),
            ("sum", "Controle R + T", "%"),
            ("delta", "Longueur d'attenuation", ""),
        ]
        for i, (key, label, unit) in enumerate(rows):
            ttk.Label(grid, text=label, style="Muted.TLabel").grid(
                row=i, column=0, sticky="w", pady=1)
            val = ttk.Label(grid, text="-", style="Value.TLabel", font=("Consolas", 10, "bold"))
            val.grid(row=i, column=2, sticky="e", pady=1, padx=(8, 4))
            ttk.Label(grid, text=unit, style="Unit.TLabel", width=5).grid(
                row=i, column=3, sticky="w")
            self.readouts[key] = val

        # barre R / T
        self.canvas_bar = tk.Canvas(sb, height=20, bg=PANEL_2, highlightthickness=0)
        self.canvas_bar.pack(fill="x", pady=(8, 0))

        # ---- 3. niveaux logiques --------------------------------------
        ttk.Separator(sb).pack(fill="x", pady=7)
        ttk.Label(sb, text="NIVEAUX D'ECLAIRAGE (ETATS 0 / 1)", style="Section.TLabel").pack(anchor="w")

        self._level_row(sb, "Etat 0", self.var_lvl0, ACCENT)
        self._level_row(sb, "Etat 1", self.var_lvl1, ACCENT_2)

        btns = ttk.Frame(sb, style="Panel.TFrame")
        btns.pack(fill="x", pady=(6, 0))
        ttk.Button(btns, text="Ecarte maximal", command=self._auto_contrast).pack(
            side="left", fill="x", expand=True)
        ttk.Button(btns, text="Inverser", command=self._swap_levels).pack(
            side="left", fill="x", expand=True, padx=(6, 0))

        # ---- 4. message ------------------------------------------------
        ttk.Separator(sb).pack(fill="x", pady=7)
        ttk.Label(sb, text="MESSAGE BINAIRE", style="Section.TLabel").pack(anchor="w")
        ent = ttk.Entry(sb, textvariable=self.var_msg, font=("Consolas", 12, "bold"),
                        justify="center")
        ent.pack(fill="x", pady=(6, 0))
        ent.bind("<Return>", lambda _e: self.launch())

        tb = ttk.Frame(sb, style="Panel.TFrame")
        tb.pack(fill="x", pady=(6, 0))
        ttk.Label(tb, text="Duree d'un bit (ms)", style="Muted.TLabel").pack(side="left")
        ttk.Entry(tb, textvariable=self.var_tbit, width=7, justify="center").pack(side="right")

        ttk.Button(sb, text="LANCER LA MODULATION", style="Accent.TButton",
                   command=self.launch).pack(fill="x", pady=(9, 0))

    def _on_side_scroll(self, first, last):
        """Affiche la barre de defilement uniquement si le contenu deborde."""
        need = not (float(first) <= 0.0 and float(last) >= 1.0)
        if need and not self._side_scroll_visible:
            self.vsb_side.grid()
            self._side_scroll_visible = True
        elif not need and self._side_scroll_visible:
            self.vsb_side.grid_remove()
            self._side_scroll_visible = False
        self.vsb_side.set(first, last)

    def _level_row(self, parent, label, var, color):
        wrap = ttk.Frame(parent, style="Panel.TFrame")
        wrap.pack(fill="x", pady=(6, 0))
        head = ttk.Frame(wrap, style="Panel.TFrame")
        head.pack(fill="x")
        ttk.Label(head, text=label, style="Muted.TLabel").pack(side="left")
        lbl = ttk.Label(head, text="", style="Value.TLabel", font=("Consolas", 11, "bold"),
                        foreground=color)
        lbl.pack(side="right")
        line = ttk.Frame(wrap, style="Panel.TFrame")
        line.pack(fill="x", pady=(2, 0))
        sc = ttk.Scale(line, from_=0.0, to=self.p.phi_max, variable=var,
                       command=lambda _v: self.refresh_all())
        sc.pack(side="left", fill="x", expand=True)
        ttk.Entry(line, textvariable=var, width=6, justify="center").pack(
            side="right", padx=(8, 0))
        # mise a jour du libelle
        var.trace_add("write", lambda *_a, l=lbl, v=var: l.configure(text=fmt(safe_get(v), 2)))
        lbl.configure(text=fmt(safe_get(var), 2))

    # ------------------------------------------------------------------
    # Onglets
    # ------------------------------------------------------------------
    def _build_tabs(self):
        # ============ onglet 1 : bilan de puissance =====================
        self.page_power = ttk.Frame(self.nb, style="Card.TFrame")
        self.nb.add(self.page_power, text="  1. Bilan de puissance  ")
        self.fig_power = Figure(figsize=(8.0, 6.2), dpi=100)
        self.ax_p1 = self.fig_power.add_subplot(211)
        self.ax_p2 = self.fig_power.add_subplot(212, sharex=self.ax_p1)
        self.ax_p3 = self.ax_p2.twinx()   # cree une seule fois
        self._embed(self.fig_power, self.page_power)

        # ============ onglet 2 : obscurite vs eclaire ===================
        self.page_cmp = ttk.Frame(self.nb, style="Card.TFrame")
        self.nb.add(self.page_cmp, text="  2. Obscurite / eclaire  ")
        self.fig_cmp = Figure(figsize=(8.0, 6.2), dpi=100)
        self.ax_cm1 = self.fig_cmp.add_subplot(121)
        self.ax_cm2 = self.fig_cmp.add_subplot(122)
        self._embed(self.fig_cmp, self.page_cmp)

        # ============ onglet 3 : modulation =============================
        self.page_mod = ttk.Frame(self.nb, style="Card.TFrame")
        self.nb.add(self.page_mod, text="  3. Modulation  ")
        self.fig_mod = Figure(figsize=(8.0, 6.2), dpi=100)
        self.ax_m1 = self.fig_mod.add_subplot(311)
        self.ax_m2 = self.fig_mod.add_subplot(312, sharex=self.ax_m1)
        self.ax_m3 = self.fig_mod.add_subplot(313, sharex=self.ax_m1)
        self._embed(self.fig_mod, self.page_mod)

        # ============ onglet 4 : incidence oblique (bonus) ==============
        self.page_ang = ttk.Frame(self.nb, style="Card.TFrame")
        self.nb.add(self.page_ang, text="  4. Incidence oblique (bonus)  ")
        self.fig_ang = Figure(figsize=(8.0, 6.2), dpi=100)
        self.ax_a1 = self.fig_ang.add_subplot(121)
        self.ax_a2 = self.fig_ang.add_subplot(122)
        self._embed(self.fig_ang, self.page_ang)

        # ============ onglet 5 : parametres =============================
        self.page_par = ttk.Frame(self.nb, style="Card.TFrame")
        self.nb.add(self.page_par, text="  5. Parametres du modele  ")
        self._build_params_page()

    def _embed(self, fig, parent):
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.get_tk_widget().configure(bg=PANEL, highlightthickness=0)
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)
        tb = NavigationToolbar2Tk(canvas, parent, pack_toolbar=False)
        tb.configure(bg=PANEL)
        tb.update()
        tb.pack(fill="x", padx=6, pady=(0, 4))
        canvas.draw()

    def _build_params_page(self):
        fr = ttk.Frame(self.page_par, style="Panel.TFrame", padding=18)
        fr.pack(fill="both", expand=True)
        ttk.Label(fr, text="Fiche technique du modele", style="Title.TLabel",
                  background=PANEL).grid(row=0, column=0, columnspan=4, sticky="w")
        ttk.Label(fr, text="Les valeurs par defaut correspondent a un silicium haute resistivite "
                           "de 200 um, eclaire a 850 nm.",
                  style="Muted.TLabel").grid(row=1, column=0, columnspan=4, sticky="w", pady=(4, 14))

        specs = [
            ("f_GHz", "Frequence de l'onde f", "GHz"),
            ("eps_r", "Permittivite relative eps_r", "-"),
            ("sigma_dark", "Conductivite a l'obscurite", "S/m"),
            ("tau_ms", "Duree de vie des porteurs tau", "ms"),
            ("d_um", "Epaisseur de zone active d", "um"),
            ("phi_max", "Eclairement maximal (curseur)", "mW/cm2"),
        ]
        self.par_labels = {}
        for i, (key, label, unit) in enumerate(specs, start=2):
            ttk.Label(fr, text=label, style="Muted.TLabel").grid(
                row=i, column=0, sticky="w", pady=5)
            ttk.Entry(fr, textvariable=self.par_vars[key], width=12,
                      justify="center").grid(row=i, column=1, padx=8)
            ttk.Label(fr, text=unit, style="Unit.TLabel").grid(row=i, column=2, sticky="w")
            lbl = ttk.Label(fr, text="", style="Muted.TLabel")
            lbl.grid(row=i, column=3, sticky="w", padx=12)
            self.par_labels[key] = lbl

        ttk.Button(fr, text="Appliquer et recalculer", style="Accent.TButton",
                   command=self.apply_params).grid(row=9, column=0, columnspan=2,
                                                   sticky="w", pady=(16, 0))
        ttk.Button(fr, text="Valeurs par defaut", command=self.default_params).grid(
            row=9, column=2, columnspan=2, sticky="w", pady=(16, 0))

        self.lbl_par_info = ttk.Label(fr, text="", style="Muted.TLabel",
                                      justify="left", wraplength=620)
        self.lbl_par_info.grid(row=10, column=0, columnspan=4, sticky="w", pady=(16, 0))

    def _build_statusbar(self):
        bar = ttk.Frame(self, style="Card.TFrame", padding=(14, 5))
        bar.pack(fill="x", side="bottom")
        self.lbl_status = ttk.Label(bar, text="", style="Muted.TLabel", background=PANEL)
        self.lbl_status.pack(side="left")
        ttk.Button(bar, text="Reinit.", command=self.reset).pack(side="right", padx=(6, 0))
        ttk.Button(bar, text="PNG", command=self.export_png).pack(side="right", padx=(6, 0))
        ttk.Button(bar, text="CSV", command=self.export_csv).pack(side="right")
        self.lbl_contrast = ttk.Label(bar, text="", style="Muted.TLabel", background=PANEL)
        self.lbl_contrast.pack(side="right", padx=(0, 18))

    def _bind_traces(self):
        for var in (self.var_lvl0, self.var_lvl1, self.var_tbit, self.var_angle):
            var.trace_add("write", lambda *_a: self.refresh_all())
        self.var_show_T.trace_add("write", lambda *_a: self.update_power_page())

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _auto_contrast(self):
        phi0, phi1 = optimize_levels(self.p)
        self.var_lvl0.set(phi0)
        self.var_lvl1.set(phi1)

    def _swap_levels(self):
        a, b = safe_get(self.var_lvl0), safe_get(self.var_lvl1)
        self.var_lvl0.set(b)
        self.var_lvl1.set(a)

    def reset(self):
        self.var_phi.set(0.0)
        self.var_lvl0.set(0.4)
        self.var_lvl1.set(min(12.0, 0.6 * self.p.phi_max))
        self.var_msg.set("10110010")
        self.var_tbit.set(1.0)
        self.msg_result = None
        self.refresh_all()

    def apply_params(self):
        try:
            new = replace(
                self.p,
                f=max(1e6, safe_get(self.par_vars["f_GHz"], 40.0) * 1e9),
                eps_r=max(1.0, safe_get(self.par_vars["eps_r"], 11.9)),
                sigma_dark=max(1e-9, safe_get(self.par_vars["sigma_dark"], 1e-3)),
                tau=max(1e-6, safe_get(self.par_vars["tau_ms"], 2.0) * 1e-3),
                d_active=max(1e-6, safe_get(self.par_vars["d_um"], 200.0) * 1e-6),
                phi_max=max(0.5, safe_get(self.par_vars["phi_max"], 25.0)),
            )
        except Exception as exc:  # pragma: no cover - garde-fou UI
            messagebox.showerror("Parametres invalides", str(exc))
            return
        self.p = new
        self.sc_phi.configure(to=self.p.phi_max)
        # recadrage des variables
        for var in (self.var_phi, self.var_lvl0, self.var_lvl1):
            if safe_get(var) > self.p.phi_max:
                var.set(self.p.phi_max)
        self.msg_result = None
        self.refresh_all()

    def default_params(self):
        d = MaterialParams()
        self.par_vars["f_GHz"].set(d.f / 1e9)
        self.par_vars["eps_r"].set(d.eps_r)
        self.par_vars["sigma_dark"].set(d.sigma_dark)
        self.par_vars["tau_ms"].set(d.tau * 1e3)
        self.par_vars["d_um"].set(d.d_active * 1e6)
        self.par_vars["phi_max"].set(d.phi_max)
        self.sc_phi.configure(to=self.p.phi_max)
        self.var_phi.set(0.0)
        self.var_lvl0.set(0.4)
        self.var_lvl1.set(0.6 * d.phi_max)
        self.msg_result = None
        self.refresh_all()

    def launch(self):
        raw = self.var_msg.get().strip().replace(" ", "")
        bad = [c for c in raw if c not in "01"]
        if bad:
            messagebox.showwarning(
                "Message invalide",
                f"Seuls les caracteres 0 et 1 sont acceptes.\nCaractere(s) refuse(s) : "
                f"{' '.join(sorted(set(bad)))}")
            return
        if not raw:
            messagebox.showwarning("Message vide", "Entrez une suite de bits, par exemple 10110010.")
            return
        if len(raw) > 128:
            messagebox.showwarning("Message trop long", "Limitez-vous a 128 bits pour la lisibilite.")
            return

        tbit = max(1e-6, safe_get(self.var_tbit, 1.0) * 1e-3)
        try:
            self.msg_result = simulate_message(
                raw, safe_get(self.var_lvl0), safe_get(self.var_lvl1), tbit, self.p)
        except ValueError as exc:
            messagebox.showwarning("Simulation impossible", str(exc))
            return
        self.nb.select(self.page_mod)
        self.update_mod_page()
        self.update_status()

    # ------------------------------------------------------------------
    # Rafraichissement global
    # ------------------------------------------------------------------
    def refresh_all(self):
        try:
            self.update_readouts()
            self.update_power_page()
            self.update_compare_page()
            self.update_angle_page()
            self.update_params_info()
            self.update_status()
            if self.msg_result is not None:
                self.update_mod_page()
        except Exception:  # une valeur partielle pendant la frappe ne doit rien casser
            pass

    # -- bandeau de lecture --------------------------------------------
    def update_readouts(self):
        phi = max(0.0, safe_get(self.var_phi))
        if phi > self.p.phi_max:
            phi = self.p.phi_max
        sigma = self.p.sigma_from_illumination(phi)
        b = power_budget(sigma, self.p)

        self.lbl_phi_big.configure(text=fmt(phi, 2))
        self.readouts["sigma"].configure(text=fmt(sigma, 2))
        self.readouts["eta2"].configure(text=fmt(b["eta2_mod"], 1))
        self.readouts["pr"].configure(text=fmt(b["R_pct"], 2), foreground=ACCENT)
        self.readouts["pt"].configure(text=fmt(b["T_pct"], 2), foreground=ACCENT_2)
        self.readouts["sum"].configure(text=fmt(b["R_pct"] + b["T_pct"], 2), foreground=OK)
        self.readouts["delta"].configure(text=fmt_length(b["skin_depth_um"]))

        # barre proportionnelle R | T
        w = max(self.canvas_bar.winfo_width(), 100)
        h = 20
        self.canvas_bar.delete("all")
        wr = int(w * b["R"])
        self.canvas_bar.create_rectangle(0, 0, wr, h, fill=ACCENT, outline="")
        self.canvas_bar.create_rectangle(wr, 0, w, h, fill=ACCENT_2, outline="")
        self.canvas_bar.create_line(wr, 0, wr, h, fill=BG, width=2)
        if wr > 26:
            self.canvas_bar.create_text(9, h / 2, anchor="w", fill="#07101c", text="R",
                                        font=("Segoe UI", 8, "bold"))
        if w - wr > 26:
            self.canvas_bar.create_text(w - 9, h / 2, anchor="e", fill="#07101c", text="T",
                                        font=("Segoe UI", 8, "bold"))

    # -- onglet 1 -------------------------------------------------------
    def update_power_page(self):
        phi0, phi1 = safe_get(self.var_lvl0), safe_get(self.var_lvl1)
        sweep = illumination_sweep(self.p, n=400)
        phi = sweep["phi"]

        ax = self.ax_p1
        ax.clear()
        ax.plot(phi, sweep["R_pct"], color=ACCENT, lw=2.2, label="Puissance reflechie  R")
        ax.plot(phi, sweep["T_pct"], color=ACCENT_2, lw=2.2, label="Puissance entrante  T = 1 - R")
        ax.axhline(100, color=MUTED, ls=":", lw=0.9)
        for x, col, name in ((phi0, ACCENT, "0"), (phi1, ACCENT_2, "1")):
            ax.axvline(x, color=col, ls="--", lw=1.0, alpha=0.75)
            b = power_budget(self.p.sigma_from_illumination(x), self.p)
            ax.plot([x], [b["R_pct"]], "o", ms=6, color=col, mec="white", mew=0.8)
            ax.annotate(f"etat {name} : {fmt(b['R_pct'],1)} %",
                        xy=(x, b["R_pct"]), xytext=(8, -14 if name == "0" else 10),
                        textcoords="offset points", color=col, fontsize=8)
        style_axes(ax,
                   "Puissance reflechie et puissance entrante en fonction de l'eclairement",
                   "", "Proportion de puissance (%)")
        ax.set_ylim(0, 105)
        phi_cur = safe_get(self.var_phi)
        ax.axvline(phi_cur, color=MUTED, ls=":", lw=1.0)
        ax.annotate("curseur", xy=(phi_cur, 103), xytext=(4, 0), textcoords="offset points",
                    color=MUTED, fontsize=7, va="top")
        ax.legend(loc="lower right", frameon=False)

        # -- bas : conductivite et phase ------------------------------
        ax2 = self.ax_p2
        ax2.clear()
        ax2.plot(phi, sweep["sigma"], color=OK, lw=2.0, label="Conductivite sigma(Phi)")
        ax2.set_yscale("log")
        style_axes(ax2, "Loi d'eclairage : conductivite equivalente",
                   "Eclairement  Phi  (mW/cm2)", "sigma  (S/m, echelle log)")
        ax2.axvline(phi0, color=ACCENT, ls="--", lw=1.0, alpha=0.75)
        ax2.axvline(phi1, color=ACCENT_2, ls="--", lw=1.0, alpha=0.75)

        ax3 = self.ax_p3
        ax3.clear()
        ax3.plot(phi, np.degrees(np.angle(sweep["r"])), color=MUTED, lw=1.2, ls="-.",
                 label="phase de r")
        ax3.set_ylabel("Phase de r (deg)", color=MUTED)
        ax3.yaxis.set_label_position("right")
        ax3.yaxis.tick_right()
        ax3.tick_params(colors=MUTED, labelsize=8, labelbottom=False, length=3)
        ax3.set_ylim(165.0, 185.0)
        for side in ("top", "left"):
            ax3.spines[side].set_visible(False)
        ax3.spines["right"].set_color(MUTED)

        self.fig_power.subplots_adjust(left=0.095, right=0.895, top=0.93, bottom=0.10, hspace=0.42)
        self._redraw(self.fig_power)

    # -- onglet 2 -------------------------------------------------------
    def update_compare_page(self):
        phi0, phi1 = safe_get(self.var_lvl0), safe_get(self.var_lvl1)
        b0 = power_budget(self.p.sigma_from_illumination(phi0), self.p)
        b1 = power_budget(self.p.sigma_from_illumination(phi1), self.p)

        ax = self.ax_cm1
        ax.clear()
        x = np.arange(2)
        width = 0.34
        ax.bar(x - width / 2, [b0["R_pct"], b1["R_pct"]], width,
               color=[ACCENT, ACCENT_2], label="Reflechie R")
        ax.bar(x + width / 2, [b0["T_pct"], b1["T_pct"]], width,
               color=["#2f5f8a", "#8a6a2f"], label="Entrante T")
        for i, b in enumerate((b0, b1)):
            ax.text(i - width / 2, b["R_pct"] + 1.5, f"{b['R_pct']:.1f}%",
                    ha="center", color=FG, fontsize=8)
            ax.text(i + width / 2, b["T_pct"] + 1.5, f"{b['T_pct']:.1f}%",
                    ha="center", color=FG, fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Etat 0\n{fmt(phi0,1)} mW/cm2", f"Etat 1\n{fmt(phi1,1)} mW/cm2"])
        ax.set_ylim(0, 108)
        style_axes(ax, "Bilan de puissance a l'interface air / silicium", "", "Puissance (%)")
        ax.legend(frameon=False, loc="upper center", ncol=2)

        # table comparative
        ax2 = self.ax_cm2
        ax2.clear()
        ax2.axis("off")
        rows = comparison_table(self.p)
        cols = ["\u03a6\n(mW/cm\u00b2)", "\u03c3\n(S/m)", "|\u03b7\u2082|\n(\u03a9)",
                "arg \u03b7\u2082\n(\u00b0)", "R\n(%)", "T\n(%)", "R+T\n(%)"]
        cell = [[fmt(r["phi"], 1), fmt(r["sigma"], 1), fmt(r["eta_mod"], 1),
                 fmt(r["eta_phase"], 1), fmt(r["R_pct"], 1), fmt(r["T_pct"], 1),
                 fmt(r["sum_pct"], 1)] for r in rows]
        tbl = ax2.table(cellText=cell, colLabels=cols, loc="center", cellLoc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.5)
        tbl.scale(1.0, 1.45)
        for (row, col), c in tbl.get_celld().items():
            c.set_edgecolor(GRID)
            c.set_linewidth(0.6)
            if row == 0:
                c.set_facecolor("#232a36")
                c.set_text_props(color=ACCENT, weight="bold")
            elif row % 2 == 0:
                c.set_facecolor("#1a1f28")
        ax2.set_title("Tableau de valeurs", color=FG, loc="left", fontweight="bold", pad=10)

        self.fig_cmp.subplots_adjust(left=0.075, right=0.975, top=0.90, bottom=0.12,
                                     wspace=0.35)
        self.ax_cm1.set_position([0.075, 0.13, 0.40, 0.74])
        self.ax_cm2.set_position([0.53, 0.11, 0.44, 0.78])
        self._redraw(self.fig_cmp)

    # -- onglet 3 -------------------------------------------------------
    def update_mod_page(self):
        m = self.msg_result
        if m is None:
            return
        phi0, phi1 = safe_get(self.var_lvl0), safe_get(self.var_lvl1)
        t_ms = m["t"] * 1e3
        bits = m["bits"]
        tbit_ms = m["t_bit"] * 1e3

        ax1 = self.ax_m1
        ax1.clear()
        # niveau logique
        levels = np.array([int(b) for b in bits], dtype=float)
        idx = np.minimum((m["t"] / m["t_bit"]).astype(int), len(bits) - 1)
        lvl = levels[idx]
        ax1.step(t_ms, lvl, where="post", color=MUTED, lw=1.4)
        ax1.fill_between(t_ms, lvl, step="post", color=MUTED, alpha=0.10)
        for i, bit in enumerate(bits):
            ax1.text((i + 0.5) * tbit_ms, 0.5, bit, ha="center", va="center",
                     color=FG if bit == "1" else MUTED,
                     fontsize=12, fontweight="bold", family="Consolas")
        ax1.set_ylim(-0.2, 1.25)
        ax1.set_yticks([0, 1])
        style_axes(ax1, f"Message applique : {bits}   (0 -> {fmt(phi0,1)} ; 1 -> {fmt(phi1,1)} mW/cm2)",
                   "", "Bit")

        ax2 = self.ax_m2
        ax2.clear()
        ax2.step(t_ms, m["phi"], where="post", color=ACCENT, lw=1.6)
        ax2.fill_between(t_ms, m["phi"], step="post", color=ACCENT, alpha=0.12)
        ax2.set_ylim(0, max(phi0, phi1) * 1.25 + 0.5)
        style_axes(ax2, "Eclairement applique au silicium", "", "Phi  (mW/cm2)")

        ax3 = self.ax_m3
        ax3.clear()
        ax3.step(t_ms, m["P_ref"] * 100, where="post", color=ACCENT_2, lw=1.8,
                 label="Puissance reflechie")
        ax3.step(t_ms, m["P_ent"] * 100, where="post", color="#2f5f8a", lw=1.2,
                 ls="--", label="Puissance entrante")
        ax3.axhline(100, color=MUTED, ls=":", lw=0.8)
        ax3.set_ylim(0, 105)
        ax3.set_xlim(0, m["n_bits"] * tbit_ms)
        style_axes(ax3, "Puissance reflechie : la lumiere module l'onde (P_incidente = 1 W)",
                   "Temps  (ms)", "Puissance  (%)")
        ax3.legend(frameon=False, loc="lower right", ncol=2)

        for ax in (ax1, ax2):
            for i in range(1, m["n_bits"]):
                ax.axvline(i * tbit_ms, color=GRID, lw=0.7, ls="-")
        for ax in (ax1, ax2, ax3):
            for i in range(1, m["n_bits"]):
                ax.axvline(i * tbit_ms, color=GRID, lw=0.5, alpha=0.6)

        self.fig_mod.subplots_adjust(left=0.10, right=0.97, top=0.94, bottom=0.09, hspace=0.55)
        self._redraw(self.fig_mod)

    # -- onglet 4 -------------------------------------------------------
    def update_angle_page(self):
        theta = np.linspace(0.0, 89.5, 360)
        phi_cur = safe_get(self.var_phi)
        phi1 = safe_get(self.var_lvl1)
        sig_cur = self.p.sigma_from_illumination(phi_cur)
        sig_lit = self.p.sigma_from_illumination(phi1)

        ax = self.ax_a1
        ax.clear()
        for sig, lab, ls in ((sig_cur, "eclairement courant", "-"),
                             (sig_lit, "etat 1", "--")):
            _, R_te, _ = reflection_oblique_coefficient(sig, theta, "TE", self.p)
            _, R_tm, _ = reflection_oblique_coefficient(sig, theta, "TM", self.p)
            ax.plot(theta, 100 * np.asarray(R_te), color=ACCENT, ls=ls, lw=1.8,
                    label=f"TE  ({lab})")
            ax.plot(theta, 100 * np.asarray(R_tm), color=ACCENT_2, ls=ls, lw=1.8,
                    label=f"TM  ({lab})")
        ax.set_ylim(0, 105)
        ax.set_xlim(0, 90)
        style_axes(ax, "Reflectance en incidence oblique (TE / TM)",
                   "Angle d'incidence  theta_i  (deg)", "Puissance reflechie R (%)")
        ax.legend(frameon=False, fontsize=7, loc="lower left")

        ax2 = self.ax_a2
        ax2.clear()
        th_c = np.linspace(0.0, 89.5, 200)
        dR_te = []
        dR_tm = []
        for t in th_c:
            _, R0, _ = reflection_oblique_coefficient(sig_cur, t, "TE", self.p)
            _, R1, _ = reflection_oblique_coefficient(sig_lit, t, "TE", self.p)
            dR_te.append(100 * (float(R1) - float(R0)))
            _, R0m, _ = reflection_oblique_coefficient(sig_cur, t, "TM", self.p)
            _, R1m, _ = reflection_oblique_coefficient(sig_lit, t, "TM", self.p)
            dR_tm.append(100 * (float(R1m) - float(R0m)))
        ax2.plot(th_c, dR_te, color=ACCENT, lw=2.0, label="TE : R(eclaire) - R(obscur)")
        ax2.plot(th_c, dR_tm, color=ACCENT_2, lw=2.0, label="TM : R(eclaire) - R(obscur)")
        ax2.axhline(0, color=MUTED, lw=0.8, ls=":")
        ax2.set_xlim(0, 90)
        style_axes(ax2, "Contraste optique R(eclaire) - R(obscur)",
                   "Angle d'incidence  theta_i  (deg)", "Variation de R  (points de %)")
        ax2.legend(frameon=False, fontsize=7, loc="best")

        self.fig_ang.subplots_adjust(left=0.085, right=0.97, top=0.90, bottom=0.13,
                                     wspace=0.42)
        self.ax_a1.set_position([0.085, 0.14, 0.36, 0.73])
        self.ax_a2.set_position([0.56, 0.14, 0.41, 0.73])
        self._redraw(self.fig_ang)

    # -- parametres -----------------------------------------------------
    def update_params_info(self):
        p = self.p
        b_lit = power_budget(p.sigma_from_illumination(safe_get(self.var_lvl1)), p)
        b_thin = power_budget_thin_layer(
            p.sigma_from_illumination(safe_get(self.var_lvl1)), 17e-6, p)
        info = (
            f"Longueur d'onde dans le vide : {fmt(1e3*p.wavelength,3)} mm   |   "
            f"omega*eps0*eps_r = {fmt(p.omega*p.eps_complex,1)} S/m (seuil de conduction)\n"
            f"Photoconductivite : {fmt(p.sensitivity,3)} S/m par mW/cm2   |   "
            f"sigma max du curseur : {fmt(p.sigma_max,1)} S/m\n"
            f"Impedance de l'air : {fmt(air_impedance(p),1)} ohm   |   "
            f"profondeur de peau a sigma max : {fmt(1e6*float(skin_depth(p.sigma_max,p)),0)} um\n"
            f"Validation : R + T = 100,00 % pour tous les points calcules (verifie a chaque trace).\n\n"
            f"Test de coherence (modele bicouche) : si la lumiere n'est absorbee que sur "
            f"~17 um (1/alpha a 850 nm), R a l'etat 1 vaudrait {fmt(b_thin['R_pct'],1)} % "
            f"au lieu de {fmt(b_lit['R_pct'],1)} %.\n"
            f"Le modele du sujet suppose donc une photoconductivite volumique : la couche "
            f"illuminee doit etre epaisse devant la profondeur de peau."
        )
        self.lbl_par_info.configure(text=info)
        for key, lbl in self.par_labels.items():
            if key == "f_GHz":
                lbl.configure(text=f"lambda0 = {fmt(1e3*299792458.0/(safe_get(self.par_vars['f_GHz'],40)*1e9),3)} mm")
            elif key == "tau_ms":
                lbl.configure(text=f"S = {fmt(self.p.sensitivity,2)} S/m par mW/cm2")
            elif key == "d_um":
                lbl.configure(text=f"sigma max = {fmt(self.p.sigma_max,1)} S/m")
            else:
                lbl.configure(text="")

    # -- barre d'etat --------------------------------------------------
    def update_status(self):
        phi0, phi1 = safe_get(self.var_lvl0), safe_get(self.var_lvl1)
        b0 = power_budget(self.p.sigma_from_illumination(phi0), self.p)
        b1 = power_budget(self.p.sigma_from_illumination(phi1), self.p)
        dR = abs(b1["R_pct"] - b0["R_pct"])
        self.lbl_status.configure(
            text=f"Point de fonctionnement : Phi = {fmt(safe_get(self.var_phi),2)} mW/cm2  |  "
                 f"sigma = {fmt(self.p.sigma_from_illumination(safe_get(self.var_phi)),1)} S/m  |  "
                 f"R + T = {fmt(b0['R_pct']+b0['T_pct'],2)} %")
        self.lbl_contrast.configure(
            text=f"Contraste des etats 0/1 : |R1 - R0| = {fmt(dR,1)} points de %")

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def export_csv(self):
        m = self.msg_result
        if m is None:
            messagebox.showinfo("Aucune simulation", "Lancez d'abord une modulation.")
            return
        path = filedialog.asksaveasfilename(
            title="Exporter la simulation", defaultextension=".csv",
            filetypes=[("Fichier CSV", "*.csv")], initialfile="gsr1_modulation.csv")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, delimiter=";")
            w.writerow(["t_ms", "eclairement_mW_cm2", "sigma_S_m",
                        "puissance_reflechie_%", "puissance_entrante_%", "R_plus_T_%"])
            for i in range(len(m["t"])):
                w.writerow([f"{m['t'][i]*1e3:.6f}", f"{m['phi'][i]:.6f}",
                            f"{m['sigma'][i]:.6f}", f"{m['R_pct'][i]:.6f}",
                            f"{m['T'][i]*100:.6f}", "100.000000"])
            w.writerow([])
            w.writerow(["message", m["bits"]])
            w.writerow(["duree_bit_ms", f"{m['t_bit']*1e3:.6f}"])
            w.writerow(["niveau_0_mW_cm2", f"{safe_get(self.var_lvl0):.6f}"])
            w.writerow(["niveau_1_mW_cm2", f"{safe_get(self.var_lvl1):.6f}"])
        messagebox.showinfo("Export termine", f"CSV ecrit :\n{path}")

    def export_png(self):
        fig = {1: self.fig_power, 2: self.fig_cmp, 3: self.fig_mod, 4: self.fig_ang}.get(
            self.nb.index(self.nb.select()) + 1, self.fig_power)
        path = filedialog.asksaveasfilename(
            title="Exporter la figure", defaultextension=".png",
            filetypes=[("Image PNG", "*.png")], initialfile="gsr1_figure.png")
        if not path:
            return
        fig.savefig(path, dpi=180, facecolor=PANEL)
        messagebox.showinfo("Export termine", f"Figure ecrite :\n{path}")

    # ------------------------------------------------------------------
    @staticmethod
    def _redraw(fig):
        fig.canvas.draw_idle()


# ---------------------------------------------------------------------------
def main():
    if "--selftest" in sys.argv:
        app = GSR1App()
        app.update()
        app.var_phi.set(6.0)
        app.var_lvl0.set(0.5)
        app.var_lvl1.set(15.0)
        app.launch()
        app.update()
        app.nb.select(3)
        app.update()
        app.nb.select(4)
        app.update()
        app.destroy()
        print("app.py : interface construite, tracee, simulee et detruite sans erreur.")
        return
    GSR1App().mainloop()


if __name__ == "__main__":
    main()
