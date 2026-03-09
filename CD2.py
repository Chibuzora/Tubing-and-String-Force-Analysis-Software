"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         WELLBORE INTERVENTION STRING FORCE ANALYZER  v2.0                  ║
║         Slickline & Wireline Deployment  ·  Field Units (ft, lbf, psi)     ║
╚══════════════════════════════════════════════════════════════════════════════╝

All forces acting on the downhole tool + cable string at every depth step:
  1. Buoyancy            — Archimedes uplift from dynamic fluid column
  2. Mechanical Friction — Soft-string model (Johancsik 1984), rugosity-corrected
  3. Hydrodynamic Drag   — Skin (Fanning/Blasius) + Form drag (Cd) on tool
  4. Pressure Piston     — WHP × line cross-section area at stuffing box
  5. Acceleration Inertia— F = m·a during speed changes (jarring, start/stop)
  6. Temperature Effects — Thermal elongation shifts neutral-point; density correction
  7. Corkscrewing Drag   — Additional lateral force in deviated/tortuous sections
  8. Capstan Friction    — Exponential friction build-up around bends (Euler belt)
"""

from __future__ import annotations
import math, warnings
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

import numpy as np

# ── Optional matplotlib ─────────────────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.patches import FancyArrowPatch
    PLOT = True
except ImportError:
    PLOT = False
    warnings.warn("matplotlib not installed – plots skipped")

# ════════════════════════════════════════════════════════════════════════════
# CONSTANTS  (field units)
# ════════════════════════════════════════════════════════════════════════════
G          = 32.174          # ft/s²
PI         = math.pi
PPG_TO_PCF = 7.4805          # 1 ppg = 7.4805 lbf/ft³
PSI_GRAD   = 0.052           # psi per (ppg·ft)
CP_TO_SLUG = 2.0885e-5       # 1 cP  → lbf·s/ft²
FPM_TO_FPS = 1.0 / 60.0
STEEL_PPG  = 65.5            # reference density for steel
STEEL_E    = 3.0e7           # Young's modulus [psi]
STEEL_α    = 6.9e-6          # thermal expansion [1/°F]


# ════════════════════════════════════════════════════════════════════════════
# INPUT DATA CLASSES
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class SurveyPoint:
    md:          float          # Measured depth  [ft]
    tvd:         float          # True vert. depth [ft]
    inclination: float          # Hole angle [deg]  0=vertical
    azimuth:     float = 0.0    # Azimuth    [deg]
    temperature: float = 60.0   # Local temp  [°F]


@dataclass
class FluidProfile:
    """Depth-indexed fluid properties (one entry per survey point)."""
    density_ppg:  List[float]   # [ppg]   vs MD
    viscosity_cp: List[float]   # [cP]    vs MD
    whp_psi:      float         # Wellhead (surface) pressure  [psi]
    bhp_psi:      float         # Bottomhole reservoir pressure [psi]
    gas_ratio:    float = 0.0   # GOR – used for near-surface density correction


@dataclass
class TubingSpecs:
    id_inches:       float          # Inner diameter [in]
    rugosity_inches: float = 0.002  # Absolute roughness [in]

    @property
    def id_ft(self):      return self.id_inches / 12.0
    @property
    def area_in2(self):   return PI * (self.id_inches / 2)**2


@dataclass
class ToolstringSpecs:
    od_inches:           float          # Max OD            [in]
    length_ft:           float          # Total length       [ft]
    dry_weight_lbf:      float          # Weight in air      [lbf]
    weaklink_lbf:        float          # Weakest component  [lbf]
    Cd:                  float = 1.2    # Form-drag coefficient
    surface_ft2:         float = 0.0    # Lateral wetted area (0=auto-calc)

    @property
    def od_ft(self):         return self.od_inches / 12.0
    @property
    def frontal_area_ft2(self): return PI / 4.0 * self.od_ft**2
    @property
    def wetted_area_ft2(self):
        return (self.surface_ft2 if self.surface_ft2
                else PI * self.od_ft * self.length_ft)


@dataclass
class StringSpecs:
    """Slickline OR wireline cable."""
    diameter_inches:   float
    mass_per_ft_lbm:   float          # Linear mass density [lbm/ft]
    breaking_strength: float          # MBS from mfr data sheet [lbf]
    string_type:       str = "slickline"   # "slickline" | "wireline"
    torque_rating:     float = 0.0    # ft·lbf (wireline armour limit)

    @property
    def dia_ft(self):    return self.diameter_inches / 12.0
    @property
    def area_in2(self):  return PI * (self.diameter_inches / 2)**2
    @property
    def area_ft2(self):  return PI / 4.0 * self.dia_ft**2


@dataclass
class OperationalParams:
    target_depth_ft:  float
    step_ft:          float = 10.0
    speed_fpm:        float = 60.0          # nominal running speed
    accel_fps2:       float = 0.5           # acceleration during jarring/start
    safety_factor:    float = 0.85          # applied to rated strengths
    mu_friction:      float = 0.25          # steel-on-steel in tubing
    mode:             str   = "pulling_out" # "running_in" | "pulling_out"
    surface_temp_f:   float = 80.0          # surface temperature [°F]
    ref_temp_f:       float = 60.0          # installation reference temp [°F]


# ════════════════════════════════════════════════════════════════════════════
# OUTPUT CONTAINER
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class DepthResult:
    md:               float
    tvd:              float
    inc_deg:          float

    # ── Individual forces [lbf] ──────────────────────────────────────────
    f_weight_air:     float   # Gross air weight  (string + tool)
    f_buoyancy:       float   # Archimedes uplift  (positive up)
    f_friction:       float   # Soft-string + rugosity mechanical drag
    f_capstan:        float   # Capstan (Euler) exponential bend friction
    f_hydro:          float   # Hydrodynamic skin + form drag
    f_piston:         float   # WHP piston ejection at surface
    f_inertia:        float   # m·a acceleration/deceleration force
    f_thermal:        float   # Thermal elongation axial force
    f_corkscrew:      float   # Corkscrewing lateral drag in deviated hole

    # ── Summaries ────────────────────────────────────────────────────────
    net_weight:       float   # f_weight_air − f_buoyancy  (+ = down)
    total_resistance: float   # Sum of all resistance forces
    required_tension: float   # Surface tension needed to maintain motion
    max_safe_tension: float   # Governing limit × SF
    headroom:         float   # max_safe − required  (negative = danger)
    status:           str     # "OK" | "WARNING" | "CRITICAL"
    governing_limit:  str     # "weaklink" | "breaking_strength"


# ════════════════════════════════════════════════════════════════════════════
# INTERPOLATION HELPERS
# ════════════════════════════════════════════════════════════════════════════

def _interp(survey: List[SurveyPoint], vals: List[float], q: float) -> float:
    return float(np.interp(q, [s.md for s in survey], vals))

def _avg(survey: List[SurveyPoint], vals: List[float],
         d_lo: float, d_hi: float, n: int = 20) -> float:
    xs = np.linspace(d_lo, d_hi, max(n, 2))
    return float(np.mean(np.interp(xs, [s.md for s in survey], vals)))

def _tvd(survey, md):   return _interp(survey, [s.tvd for s in survey], md)
def _inc(survey, md):   return _interp(survey, [s.inclination for s in survey], md)
def _az(survey, md):    return _interp(survey, [s.azimuth for s in survey], md)
def _temp(survey, md):  return _interp(survey, [s.temperature for s in survey], md)


# ════════════════════════════════════════════════════════════════════════════
# FORCE MODELS
# ════════════════════════════════════════════════════════════════════════════

# ── 1. BUOYANCY ─────────────────────────────────────────────────────────────
def buoyancy(string: StringSpecs, tool: ToolstringSpecs,
             md: float, rho_avg_ppg: float) -> float:
    """Archimedes uplift on (string + tool) submerged volume [lbf]."""
    rho = rho_avg_ppg * PPG_TO_PCF
    v_str  = PI / 4.0 * string.dia_ft**2 * md
    v_tool = PI / 4.0 * tool.od_ft**2    * tool.length_ft
    return rho * (v_str + v_tool)


# ── 2. MECHANICAL FRICTION  (Johancsik soft-string) ─────────────────────────
def friction_soft_string(survey: List[SurveyPoint],
                         string: StringSpecs,
                         tool:   ToolstringSpecs,
                         fluid:  FluidProfile,
                         mu:     float,
                         tubing: TubingSpecs,
                         md_max: float,
                         step:   float) -> float:
    """
    Integrates soft-string drag from surface → md_max.
    N = sqrt[(w_n·sinθ)² + (T·Δθ/Δs)²]   → dF = μ·N·ds
    Rugosity factor: (1 + 12·ε/D) per API 5C3 approximation.
    """
    rug = 1.0 + 12.0 * (tubing.rugosity_inches / tubing.id_inches)
    depths = np.arange(0.0, md_max + step, step); depths[-1] = min(depths[-1], md_max)
    F_total = 0.0
    for i in range(1, len(depths)):
        lo, hi = depths[i-1], depths[i]
        ds = hi - lo;  mid = 0.5*(lo+hi)
        if ds <= 0: continue
        rho_m = _interp(survey, fluid.density_ppg, mid) * PPG_TO_PCF
        w_n   = string.mass_per_ft_lbm - rho_m * string.area_ft2   # buoyed [lbf/ft]
        inc_lo = math.radians(_inc(survey, lo))
        inc_hi = math.radians(_inc(survey, hi))
        inc_m  = 0.5*(inc_lo + inc_hi)
        dInc   = inc_hi - inc_lo
        # Approximate axial tension below this element
        rem   = max(0.0, md_max - mid)
        rho_r = _avg(survey, fluid.density_ppg, mid, md_max) * PPG_TO_PCF
        T_ax  = max(0.0,
                    string.mass_per_ft_lbm * rem + tool.dry_weight_lbf
                    - rho_r * (string.area_ft2 * rem + tool.frontal_area_ft2 * tool.length_ft))
        N_grav = abs(w_n * math.sin(inc_m))
        N_curv = abs(T_ax * dInc / ds) if ds > 0 else 0.0
        N = math.hypot(N_grav, N_curv)
        F_total += mu * N * ds * rug
    return F_total


# ── 3. CAPSTAN (EULER BELT) FRICTION ────────────────────────────────────────
def capstan_friction(survey: List[SurveyPoint],
                     string: StringSpecs,
                     mu: float,
                     md_max: float,
                     step: float,
                     T_base: float) -> float:
    """
    At each bend, T_out = T_in · e^(μ·θ_total).
    Returns the INCREMENTAL tension added by capstan effect over all bends.
    For slickline the effect is significant in dog-legs >3°/100ft.
    """
    depths = np.arange(0.0, md_max + step, step); depths[-1] = min(depths[-1], md_max)
    total_wrap_rad = 0.0
    for i in range(1, len(depths)):
        lo, hi = depths[i-1], depths[i]
        ds = hi - lo; mid = 0.5*(lo+hi)
        if ds <= 0: continue
        dInc = abs(math.radians(_inc(survey, hi)) - math.radians(_inc(survey, lo)))
        dAz  = abs(math.radians(_az(survey, hi))  - math.radians(_az(survey, lo)))
        total_wrap_rad += math.hypot(dInc, dAz)
    if total_wrap_rad <= 0:
        return 0.0
    T_capstan = T_base * (math.exp(mu * total_wrap_rad) - 1.0)
    return T_capstan


# ── 4. HYDRODYNAMIC DRAG ─────────────────────────────────────────────────────
def hydro_drag(string: StringSpecs, tool: ToolstringSpecs,
               md: float, rho_avg_ppg: float,
               mu_avg_cp: float, speed_fpm: float) -> float:
    """
    Skin drag on string + tool lateral area (Fanning friction factor).
    Form drag on tool frontal area (Cd · q · A).
    Returns total [lbf].
    """
    v   = speed_fpm * FPM_TO_FPS
    if v <= 0: return 0.0
    rho = rho_avg_ppg * PPG_TO_PCF / G        # slug/ft³
    mu  = mu_avg_cp   * CP_TO_SLUG            # lbf·s/ft²

    def skin(D_ft, L_ft) -> float:
        Re  = max(rho * v * D_ft / mu, 1e-9)
        f   = 16.0/Re if Re < 2300 else 0.079 * Re**(-0.25)
        tau = f * 0.5 * rho * v**2
        return tau * PI * D_ft * L_ft

    F_str  = skin(string.dia_ft, md)
    F_stool = skin(tool.od_ft,   tool.length_ft)
    q_dyn  = 0.5 * rho * v**2
    F_form = tool.Cd * q_dyn * tool.frontal_area_ft2
    return F_str + F_stool + F_form


# ── 5. PRESSURE PISTON ───────────────────────────────────────────────────────
def piston_force(string: StringSpecs, whp_psi: float) -> float:
    """WHP acting on line cross-section at stuffing box [lbf]."""
    return whp_psi * string.area_in2   # psi × in² = lbf


# ── 6. INERTIA FORCE ─────────────────────────────────────────────────────────
def inertia_force(string: StringSpecs, tool: ToolstringSpecs,
                  md: float, accel_fps2: float) -> float:
    """F = m·a  for string + tool during start/stop/jarring events [lbf]."""
    m_str  = string.mass_per_ft_lbm * md / G       # slug
    m_tool = tool.dry_weight_lbf / G               # slug
    return (m_str + m_tool) * accel_fps2            # lbf


# ── 7. THERMAL AXIAL FORCE ───────────────────────────────────────────────────
def thermal_force(string: StringSpecs, tool: ToolstringSpecs,
                  md: float, delta_T_avg: float) -> float:
    """
    Constrained thermal elongation creates axial load:
      F_th = E · A · α · ΔT
    ΔT = average temperature change from reference to running conditions.
    """
    A_in2  = string.area_in2                        # in²
    F_th   = STEEL_E * A_in2 * STEEL_α * delta_T_avg  # lbf
    return abs(F_th)


# ── 8. CORKSCREWING DRAG ─────────────────────────────────────────────────────
def corkscrew_drag(survey: List[SurveyPoint],
                   string: StringSpecs,
                   tubing: TubingSpecs,
                   fluid:  FluidProfile,
                   mu:     float,
                   md_max: float,
                   step:   float) -> float:
    """
    In deviated sections, string helically contacts tubing wall.
    Sinusoidal buckling normal force: N_cork ≈ w·sin(θ)·(D_tub/D_str)^0.5
    This is additional to the soft-string N computed in friction_soft_string.
    """
    depths = np.arange(0.0, md_max + step, step); depths[-1] = min(depths[-1], md_max)
    F_cork = 0.0
    ratio  = (tubing.id_inches / string.diameter_inches)**0.5
    for i in range(1, len(depths)):
        lo, hi = depths[i-1], depths[i]
        ds = hi - lo; mid = 0.5*(lo+hi)
        if ds <= 0: continue
        inc_m  = math.radians(_inc(survey, mid))
        if inc_m < math.radians(5): continue   # negligible below 5° inclination
        rho_m  = _interp(survey, fluid.density_ppg, mid) * PPG_TO_PCF
        w_n    = max(0.0, string.mass_per_ft_lbm - rho_m * string.area_ft2)
        N_cork = w_n * math.sin(inc_m) * ratio
        F_cork += mu * N_cork * ds
    return F_cork


# ════════════════════════════════════════════════════════════════════════════
# SAFETY LIMIT
# ════════════════════════════════════════════════════════════════════════════

def safe_limit(string: StringSpecs, tool: ToolstringSpecs,
               sf: float) -> Tuple[float, str]:
    """Returns (max_safe_tension [lbf], governing component name)."""
    if tool.weaklink_lbf <= string.breaking_strength:
        return tool.weaklink_lbf * sf, "weaklink"
    return string.breaking_strength * sf, "breaking_strength"


# ════════════════════════════════════════════════════════════════════════════
# MAIN ANALYSIS ENGINE
# ════════════════════════════════════════════════════════════════════════════

def analyze(survey: List[SurveyPoint],
            fluid:  FluidProfile,
            tubing: TubingSpecs,
            tool:   ToolstringSpecs,
            string: StringSpecs,
            ops:    OperationalParams) -> List[DepthResult]:
    """
    Depth-by-depth force summation from surface → target_depth.
    Returns one DepthResult per depth step.
    """
    results: List[DepthResult] = []
    limit, gov = safe_limit(string, tool, ops.safety_factor)
    pulling    = ops.mode.lower() == "pulling_out"

    depths = np.arange(0.0, ops.target_depth_ft + ops.step_ft, ops.step_ft)
    depths[-1] = min(depths[-1], ops.target_depth_ft)

    for md in depths:
        tvd = _tvd(survey, md)
        inc = _inc(survey, md)

        rho_avg = _avg(survey, fluid.density_ppg,  0.0, max(md, 1.0))
        mu_avg  = _avg(survey, fluid.viscosity_cp, 0.0, max(md, 1.0))
        T_local = _temp(survey, md)
        dT      = T_local - ops.ref_temp_f

        # ── Weight in air ────────────────────────────────────────────────
        f_wt  = string.mass_per_ft_lbm * md + tool.dry_weight_lbf

        # ── Buoyancy ─────────────────────────────────────────────────────
        f_buy = buoyancy(string, tool, md, rho_avg)

        # ── Net effective weight ─────────────────────────────────────────
        w_net = f_wt - f_buy                   # positive = downward

        # ── Soft-string mechanical friction ──────────────────────────────
        f_fric = friction_soft_string(survey, string, tool, fluid,
                                      ops.mu_friction, tubing, md, ops.step_ft)

        # ── Capstan friction ─────────────────────────────────────────────
        f_cap = capstan_friction(survey, string, ops.mu_friction,
                                 md, ops.step_ft, w_net)

        # ── Corkscrewing drag ────────────────────────────────────────────
        f_cork = corkscrew_drag(survey, string, tubing, fluid,
                                ops.mu_friction, md, ops.step_ft)

        # ── Hydrodynamic drag ────────────────────────────────────────────
        f_hyd = hydro_drag(string, tool, md, rho_avg, mu_avg, ops.speed_fpm)

        # ── Pressure piston ──────────────────────────────────────────────
        f_pist = piston_force(string, fluid.whp_psi)

        # ── Inertia ──────────────────────────────────────────────────────
        f_iner = inertia_force(string, tool, md, ops.accel_fps2)

        # ── Thermal ──────────────────────────────────────────────────────
        f_therm = thermal_force(string, tool, md, dT)

        # ── Total resistance (always opposing motion) ─────────────────────
        total_resist = f_fric + f_cap + f_cork + f_hyd + f_pist + f_iner + f_therm

        # ── Required surface tension ──────────────────────────────────────
        if pulling:
            # Must lift net weight + overcome all resistance
            req = w_net + total_resist
        else:
            # Running in: piston + resistance must be overcome; weight aids descent
            req = max(0.0, total_resist + f_pist - w_net)

        headroom = limit - req
        if headroom < 0:
            status = "CRITICAL"
        elif headroom < 0.10 * limit:
            status = "WARNING"
        else:
            status = "OK"

        results.append(DepthResult(
            md=md, tvd=tvd, inc_deg=inc,
            f_weight_air=f_wt,  f_buoyancy=f_buy,
            f_friction=f_fric,  f_capstan=f_cap,
            f_hydro=f_hyd,      f_piston=f_pist,
            f_inertia=f_iner,   f_thermal=f_therm,
            f_corkscrew=f_cork,
            net_weight=w_net,   total_resistance=total_resist,
            required_tension=req, max_safe_tension=limit,
            headroom=headroom,  status=status,
            governing_limit=gov,
        ))
    return results


# ════════════════════════════════════════════════════════════════════════════
# REPORT
# ════════════════════════════════════════════════════════════════════════════

def report(results: List[DepthResult], ops: OperationalParams,
           string: StringSpecs, tool: ToolstringSpecs) -> None:
    W = 132
    print("\n" + "═" * W)
    print(f"  WELLBORE FORCE ANALYZER │ Mode: {ops.mode.upper()} │ "
          f"SF: {ops.safety_factor:.0%} │ "
          f"Governing: {results[0].governing_limit.upper()} │ "
          f"Limit: {results[0].max_safe_tension:,.0f} lbf")
    print("═" * W)
    hdr = (f"  {'MD':>7} {'TVD':>7} {'Inc':>5} │ "
           f"{'W_air':>8} {'Buoy':>8} {'Fric':>8} {'Cap':>6} "
           f"{'Cork':>6} {'Hydro':>7} {'Pist':>6} {'Inrt':>6} {'Thm':>6} │ "
           f"{'ReqT':>9} {'MaxSafe':>9} {'Headrm':>9} │ STATUS")
    print(hdr)
    print("─" * W)
    for r in results:
        flag = {"CRITICAL": "  ▲▲▲ CRITICAL", "WARNING": "  ▲ WARNING", "OK": ""}.get(r.status, "")
        print(f"  {r.md:>7.0f} {r.tvd:>7.0f} {r.inc_deg:>5.1f} │ "
              f"{r.f_weight_air:>8.1f} {r.f_buoyancy:>8.1f} {r.f_friction:>8.1f} "
              f"{r.f_capstan:>6.1f} {r.f_corkscrew:>6.1f} {r.f_hydro:>7.1f} "
              f"{r.f_piston:>6.1f} {r.f_inertia:>6.1f} {r.f_thermal:>6.1f} │ "
              f"{r.required_tension:>9.1f} {r.max_safe_tension:>9.1f} "
              f"{r.headroom:>9.1f} │ {r.status}{flag}")
    print("═" * W)
    crit = [r.md for r in results if r.status == "CRITICAL"]
    warn = [r.md for r in results if r.status == "WARNING"]
    mh   = min(results, key=lambda r: r.headroom)
    print(f"\n  Min headroom : {mh.headroom:>9.1f} lbf at MD {mh.md:.0f} ft")
    print(f"  Critical zones: {f'{crit[0]:.0f}–{crit[-1]:.0f} ft ({len(crit)} steps)' if crit else 'None'}")
    print(f"  Warning  zones: {f'{warn[0]:.0f}–{warn[-1]:.0f} ft ({len(warn)} steps)' if warn else 'None'}\n")


# ════════════════════════════════════════════════════════════════════════════
# PLOT
# ════════════════════════════════════════════════════════════════════════════

def plot(results: List[DepthResult], save: str = "force_analysis.png") -> None:
    if not PLOT:
        print("  [skip] matplotlib unavailable"); return

    md    = [r.md               for r in results]
    req   = [r.required_tension for r in results]
    lim   = [r.max_safe_tension for r in results]
    head  = [r.headroom         for r in results]
    fric  = [r.f_friction       for r in results]
    buoy  = [r.f_buoyancy       for r in results]
    hyd   = [r.f_hydro          for r in results]
    pist  = [r.f_piston         for r in results]
    cork  = [r.f_corkscrew      for r in results]
    cap   = [r.f_capstan        for r in results]
    thm   = [r.f_thermal        for r in results]
    inrt  = [r.f_inertia        for r in results]

    fig = plt.figure(figsize=(18, 11), facecolor="#0d1117")
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.32,
                             left=0.06, right=0.97, top=0.92, bottom=0.07)

    DARK, PANEL = "#0d1117", "#161b22"
    CYAN, RED, AMBER, GREEN = "#00d4ff", "#ff4d4d", "#ffa500", "#39d353"
    GREY = "#8b949e"

    def ax_style(ax, title):
        ax.set_facecolor(PANEL)
        for sp in ax.spines.values(): sp.set_color("#30363d")
        ax.tick_params(colors=GREY, labelsize=8)
        ax.yaxis.label.set_color(GREY); ax.xaxis.label.set_color(GREY)
        ax.set_title(title, color="#e6edf3", fontsize=9, fontweight="bold", pad=6)
        ax.grid(True, color="#21262d", linewidth=0.6)
        ax.invert_yaxis()

    # ── Panel 1: Tension envelope ─────────────────────────────────────────
    ax1 = fig.add_subplot(gs[:, 0])
    ax1.plot(req, md, color=CYAN, lw=2,   label="Required tension")
    ax1.plot(lim, md, color=RED,  lw=1.5, ls="--", label="Max safe limit")
    ax1.fill_betweenx(md, req, lim,
                      where=[h >= 0 for h in head], color=GREEN, alpha=0.12, label="Safe envelope")
    ax1.fill_betweenx(md, req, lim,
                      where=[h <  0 for h in head], color=RED,   alpha=0.25, label="Exceedance")
    ax1.set_xlabel("Force [lbf]"); ax1.set_ylabel("Measured Depth [ft]")
    ax1.legend(fontsize=7, facecolor=PANEL, labelcolor=GREY, loc="lower left")
    ax_style(ax1, "Surface Tension vs Depth")

    # ── Panel 2: Force components stacked ───────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    for vals, label, color in [
            (fric, "Mech Friction", "#ff7b72"),
            (buoy, "Buoyancy",      CYAN),
            (hyd,  "Hydro Drag",    "#d2a8ff"),
            (cork, "Corkscrew",     AMBER),
            (cap,  "Capstan",       "#79c0ff"),
    ]:
        ax2.plot(vals, md, lw=1.4, label=label, color=color)
    ax2.set_xlabel("Force [lbf]"); ax2.set_ylabel("Measured Depth [ft]")
    ax2.legend(fontsize=7, facecolor=PANEL, labelcolor=GREY)
    ax_style(ax2, "Primary Force Components")

    # ── Panel 3: Secondary forces ────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(pist, md, color=RED,   lw=1.4, label=f"Piston ({pist[0]:.0f} lbf)")
    ax3.plot(thm,  md, color=AMBER, lw=1.4, label="Thermal")
    ax3.plot(inrt, md, color=GREEN, lw=1.4, label="Inertia")
    ax3.set_xlabel("Force [lbf]"); ax3.set_ylabel("Measured Depth [ft]")
    ax3.legend(fontsize=7, facecolor=PANEL, labelcolor=GREY)
    ax_style(ax3, "Secondary Forces")

    # ── Panel 4: Headroom ────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[0, 2])
    colors = [GREEN if h > 0 else RED for h in head]
    ax4.barh(md, head, color=colors, alpha=0.7, height=max(md)/len(md)*1.05)
    ax4.axvline(0, color=GREY, lw=0.8)
    ax4.set_xlabel("Headroom [lbf]"); ax4.set_ylabel("Measured Depth [ft]")
    ax_style(ax4, "Safety Headroom")

    # ── Panel 5: Inclination profile ─────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    inc_vals = [r.inc_deg for r in results]
    ax5.plot(inc_vals, md, color=CYAN, lw=1.5)
    ax5.fill_betweenx(md, 0, inc_vals, color=CYAN, alpha=0.1)
    ax5.set_xlabel("Inclination [°]"); ax5.set_ylabel("Measured Depth [ft]")
    ax_style(ax5, "Well Deviation Profile")

    fig.suptitle("WELLBORE INTERVENTION STRING FORCE ANALYZER",
                 color="#e6edf3", fontsize=13, fontweight="bold", y=0.97)

    plt.savefig(save, dpi=160, facecolor=DARK, bbox_inches="tight")
    print(f"  Plot → {save}")


# ════════════════════════════════════════════════════════════════════════════
# DEMO SCENARIO
# ════════════════════════════════════════════════════════════════════════════

def demo():
    """
    15,000 ft deviated well (38° max), 500 psi WHP, 0.092″ HS slickline.
    Demonstrates all 8 force models.
    """
    survey = [
        SurveyPoint(     0,      0,  0.0,   0, temperature= 80),
        SurveyPoint(  2000,   2000,  0.0,   0, temperature= 95),
        SurveyPoint(  6000,   6000,  0.0,   0, temperature=135),
        SurveyPoint( 10000,  10000,  0.0,   0, temperature=185),
        SurveyPoint( 10500,  10488,  8.0,  90, temperature=190),
        SurveyPoint( 11000,  10952, 18.0,  90, temperature=200),
        SurveyPoint( 12000,  11695, 38.0,  90, temperature=210),
        SurveyPoint( 13000,  12460, 38.0,  90, temperature=220),
        SurveyPoint( 15000,  13990, 38.0,  90, temperature=240),
    ]
    fluid = FluidProfile(
        density_ppg  = [6.2, 7.0, 7.5, 7.8, 7.9, 7.9, 8.0, 8.1, 8.2],
        viscosity_cp = [1.0, 1.5, 2.5, 3.5, 3.8, 4.0, 4.2, 4.5, 5.0],
        whp_psi=500, bhp_psi=4200,
    )
    tubing = TubingSpecs(id_inches=1.995, rugosity_inches=0.002)
    tool   = ToolstringSpecs(od_inches=1.5, length_ft=25,
                             dry_weight_lbf=120, weaklink_lbf=2500)
    string = StringSpecs(diameter_inches=0.092, mass_per_ft_lbm=0.028,
                         breaking_strength=3000, string_type="slickline")
    ops    = OperationalParams(target_depth_ft=15000, step_ft=500,
                               speed_fpm=60, accel_fps2=0.5,
                               safety_factor=0.85, mu_friction=0.25,
                               mode="pulling_out",
                               surface_temp_f=80, ref_temp_f=60)

    print("\n  Running wellbore force analysis …")
    res = analyze(survey, fluid, tubing, tool, string, ops)
    report(res, ops, string, tool)
    plot(res, "force_analysis.png")
    return res



if __name__ == "__main__":
    import streamlit as st

st.title("Wellbore Force Analyzer")

# Inputs in sidebar
with st.sidebar:
    td       = st.number_input("Target Depth (ft)",   value=15000)
    whp      = st.number_input("Wellhead Pressure (psi)", value=500)
    sf       = st.slider("Safety Factor", 0.5, 1.0, 0.85)
    mode     = st.selectbox("Mode", ["pulling_out", "running_in"])
    run      = st.button("Run Analysis")

if run:
    # plug sidebar values into your existing objects
    ops.target_depth_ft = td
    fluid.whp_psi       = whp
    ops.safety_factor   = sf
    ops.mode            = mode

    results = analyze(survey, fluid, tubing, tool, string, ops)

    # Table
    import pandas as pd
    df = pd.DataFrame([{
        "MD (ft)": r.md, "Required T (lbf)": r.required_tension,
        "Max Safe (lbf)": r.max_safe_tension, "Headroom": r.headroom,
        "Status": r.status
    } for r in results])
    st.dataframe(df)

    # Plot
    plot(results, "force_analysis.png")
    st.image("force_analysis.png")