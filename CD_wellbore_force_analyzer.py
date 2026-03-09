"""
=============================================================================
WELLBORE INTERVENTION STRING FORCE ANALYZER
Senior Research Engineer Implementation
=============================================================================
OBJECTIVE:
    Calculate the maximum permissible running tension for a slickline or
    wireline toolstring deployed through production tubing in a live,
    pressurized oilwell — at every linear depth from surface to TD.

PHYSICAL MODELS:
    1. Buoyancy          — True weight reduced by fluid hydrostatic uplift
    2. Mechanical Friction — Soft-string drag from wellbore deviation & rugosity
    3. Fluid Drag (Hydro) — Skin + form drag during string movement
    4. Pressure Piston    — WHP acting on line cross-section at surface

UNITS:  Field units throughout (ft, lbf, lbm, psi, in, ppg, cP, ft/min)
        Convert to SI internally where required, then back to field units.
=============================================================================
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Optional: matplotlib for plotting. Script still runs without it.
# ---------------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")          # non-interactive backend (safe for servers)
    import matplotlib.pyplot as plt
    _PLOT_AVAILABLE = True
except ImportError:                # pragma: no cover
    _PLOT_AVAILABLE = False
    warnings.warn("matplotlib not found – plots will be skipped.")


# =============================================================================
# SECTION 1 — PHYSICAL CONSTANTS
# =============================================================================
G_FT_S2   = 32.174          # ft/s²  — standard gravitational acceleration
LBM_TO_LBF = 1.0            # At standard gravity: 1 lbm weight = 1 lbf
WATER_DENSITY_PPG = 8.34    # ppg   — fresh water reference density
PI        = math.pi


# =============================================================================
# SECTION 2 — DATA CLASSES (Inputs)
# =============================================================================

@dataclass
class SurveyPoint:
    """Single row in a deviation survey."""
    md:          float   # Measured Depth      [ft]
    tvd:         float   # True Vertical Depth [ft]
    inclination: float   # Hole inclination    [deg]  0 = vertical
    azimuth:     float = 0.0  # Azimuth         [deg]  (used for 3-D friction)


@dataclass
class FluidProfile:
    """
    Depth-indexed fluid property profile.
    Each index corresponds to a survey point (by MD).
    """
    density_ppg:  List[float]   # Fluid density    [ppg]   vs depth
    viscosity_cp: List[float]   # Dynamic viscosity [cP]   vs depth
    whp_psi:      float         # Wellhead pressure [psi]
    bhp_psi:      float         # Bottomhole pressure (reservoir) [psi]


@dataclass
class TubingSpecs:
    """Production tubing through which the string is deployed."""
    id_inches:         float   # Tubing inner diameter [in]
    rugosity_inches:   float = 0.002  # Absolute roughness height [in]
    # Derived
    @property
    def id_ft(self) -> float:
        return self.id_inches / 12.0

    @property
    def flow_area_in2(self) -> float:
        return PI * (self.id_inches / 2.0) ** 2


@dataclass
class ToolstringSpecs:
    """Physical description of the downhole toolstring assembly."""
    od_inches:          float   # Maximum OD of toolstring       [in]
    length_ft:          float   # Total length of toolstring      [ft]
    dry_weight_lbf:     float   # Total dry weight in air         [lbf]
    weaklink_rating_lbf: float  # Tensile strength of weakest component [lbf]
    drag_coefficient:   float = 1.2   # Form drag Cd (bluff body default)


@dataclass
class StringSpecs:
    """Slickline or wireline string properties."""
    diameter_inches:     float   # Nominal OD [in]
    mass_per_ft_lbm:     float   # Linear mass [lbm/ft]
    breaking_strength_lbf: float # Manufacturer minimum breaking strength [lbf]
    string_type:         str = "slickline"  # "slickline" | "wireline"
    # Derived
    @property
    def area_in2(self) -> float:
        """Cross-sectional area at surface (for piston force)."""
        return PI * (self.diameter_inches / 2.0) ** 2


@dataclass
class OperationalParams:
    """Run parameters for the specific job."""
    target_depth_ft:     float   # TD of the run [ft]
    step_ft:             float = 10.0   # Depth increment [ft]
    running_speed_fpm:   float = 60.0  # Nominal running speed [ft/min]
    safety_factor:       float = 0.85  # SF on rated strengths (e.g. 0.85 = 85%)
    friction_coeff:      float = 0.25  # μ for tubing wall contact (steel-on-steel)
    operating_mode:      str   = "running_in"  # "running_in" | "pulling_out"


# =============================================================================
# SECTION 3 — RESULT CONTAINER
# =============================================================================

@dataclass
class DepthResult:
    """All forces and limits at a single depth step."""
    md_ft:                  float
    tvd_ft:                 float
    inclination_deg:        float

    # ---- Component forces [lbf] ---- positive = upward (opposing downward motion)
    string_weight_air_lbf:  float   # Weight of string from surface to this MD
    tool_weight_air_lbf:    float   # Tool dry weight (only when tool is below)
    buoyancy_lbf:           float   # Upward buoyancy on submerged assembly
    friction_lbf:           float   # Mechanical drag from wellbore geometry
    fluid_drag_lbf:         float   # Hydrodynamic drag (motion-dependent)
    piston_force_lbf:       float   # WHP piston load at surface stuffing box

    # ---- Summations [lbf] ----
    total_downward_force_lbf: float # Net effective weight (down positive)
    total_resistance_lbf:     float # Sum of friction + fluid drag + piston

    # ---- Surface tension bookkeeping [lbf] ----
    required_surface_tension_lbf:  float  # Minimum tension to hold string stationary
    max_safe_tension_lbf:          float  # Floor(weaklink_SF, brk_strength_SF)
    headroom_lbf:                  float  # max_safe - required  (negative = DANGER)
    status:                        str    # "OK" | "WARNING" | "CRITICAL"


# =============================================================================
# SECTION 4 — INTERPOLATION HELPERS
# =============================================================================

def interpolate_profile(survey: List[SurveyPoint],
                        values: List[float],
                        query_md: float) -> float:
    """
    Linear interpolation of a depth-indexed property at query_md.
    Clamps to the last known value beyond TD.
    """
    mds = [s.md for s in survey]
    return float(np.interp(query_md, mds, values))


def get_tvd_at_md(survey: List[SurveyPoint], query_md: float) -> float:
    mds  = [s.md  for s in survey]
    tvds = [s.tvd for s in survey]
    return float(np.interp(query_md, mds, tvds))


def get_inclination_at_md(survey: List[SurveyPoint], query_md: float) -> float:
    mds  = [s.md          for s in survey]
    incs = [s.inclination for s in survey]
    return float(np.interp(query_md, mds, incs))


# =============================================================================
# SECTION 5 — HYDROSTATIC PRESSURE CALCULATOR
#
#   P(z) = WHP + ∫₀ᶻ ρ(z') · g · dz'
#   In field units: P [psi] = WHP [psi] + ρ_avg [ppg] × 0.052 × TVD [ft]
#   Gradient: 0.052 psi/(ppg·ft)  — standard field conversion
# =============================================================================
PSI_PER_PPG_FT = 0.052  # psi·ft/ppg  (= 144 / 2771 approx)


def hydrostatic_pressure_psi(whp_psi: float,
                              tvd_ft:   float,
                              avg_density_ppg: float) -> float:
    """
    Hydrostatic pressure at TVD given average column density.
    """
    return whp_psi + avg_density_ppg * PSI_PER_PPG_FT * tvd_ft


# =============================================================================
# SECTION 6 — BUOYANCY MODEL
#
#  The Archimedes principle applied to a slender string + tool:
#
#    F_buoy = ρ_fluid · g · V_submerged
#
#  For a cylindrical string of diameter d_s and length L deployed to depth z:
#    V_string = (π/4)·d_s²·L
#
#  For the toolstring of OD d_t and length L_t:
#    V_tool   = (π/4)·d_t²·L_t   (simplified solid cylinder)
#
#  In field units (ppg, ft, in → lbf):
#    Buoyancy [lbf] = ρ_fluid [ppg] × 0.052 [psi/(ppg·ft)] × Volume [in³] / 144
#  Simpler: use weight-per-unit-length reduction:
#    Buoy_factor = 1 - (ρ_fluid / ρ_steel)    where ρ_steel ≈ 65.5 ppg (490 lb/ft³)
# =============================================================================
RHO_STEEL_PPG = 65.5  # equivalent ppg for steel (490 lb/ft³)
IN3_TO_FT3    = 1.0 / 1728.0
PPG_TO_LBF_FT3 = 7.4805  # 1 ppg = 7.4805 lbf/ft³  (1 US gal = 0.1337 ft³)


def buoyancy_force_lbf(string_specs:   StringSpecs,
                       tool_specs:     ToolstringSpecs,
                       md_ft:          float,
                       avg_density_ppg: float) -> float:
    """
    Compute total upward buoyancy acting on the submerged string + tool assembly.

    Args:
        md_ft          : Current measured depth (string deployed to here)
        avg_density_ppg: Average fluid density from surface to md_ft

    Returns:
        buoyancy [lbf]  (positive = upward)
    """
    rho_lbf_ft3 = avg_density_ppg * PPG_TO_LBF_FT3   # [lbf/ft³]

    # --- String volume ---
    d_str_ft   = string_specs.diameter_inches / 12.0
    v_string_ft3 = (PI / 4.0) * d_str_ft**2 * md_ft

    # --- Toolstring volume (only when tool is deployed) ---
    d_tool_ft    = tool_specs.od_inches / 12.0
    v_tool_ft3   = (PI / 4.0) * d_tool_ft**2 * tool_specs.length_ft

    total_volume_ft3 = v_string_ft3 + v_tool_ft3
    return rho_lbf_ft3 * total_volume_ft3


# =============================================================================
# SECTION 7 — EFFECTIVE WEIGHT (BUOYED WEIGHT)
#
#   W_eff = W_air - F_buoy
#   Distributed string weight: w_str [lbf/ft] = mass_per_ft × g  (= mass_per_ft in lbf/ft)
# =============================================================================

def effective_weight_lbf(string_specs:   StringSpecs,
                         tool_specs:     ToolstringSpecs,
                         md_ft:          float,
                         avg_density_ppg: float) -> Tuple[float, float, float]:
    """
    Returns (string_weight_air, tool_weight_air, net_effective_weight) all in lbf.
    Net effective weight = (string + tool) air weight − buoyancy.
    """
    w_string_air = string_specs.mass_per_ft_lbm * md_ft          # lbf
    w_tool_air   = tool_specs.dry_weight_lbf                       # lbf
    f_buoy       = buoyancy_force_lbf(string_specs, tool_specs,
                                      md_ft, avg_density_ppg)
    w_net        = w_string_air + w_tool_air - f_buoy
    return w_string_air, w_tool_air, w_net


# =============================================================================
# SECTION 8 — MECHANICAL FRICTION MODEL (SOFT-STRING)
#
#  The soft-string model (Johancsik et al., 1984) computes drag as:
#
#    dF_drag/ds = μ · N(s)
#
#  where N(s) is the normal contact force per unit length [lbf/ft]:
#
#    N(s) = √[ (w_n · sin(inc))² + (F · Δinc/Δs)² ]
#
#  For a quasi-static string under its own weight:
#    F(s)  = buoyed weight below point s
#    w_n   = buoyed weight per unit length [lbf/ft]
#    Δinc  = inclination change [rad] over segment Δs
#
#  For the RUNNING IN case, friction opposes upward motion, so it acts DOWNWARD
#  (adds to the weight the surface system must support by releasing tension).
#  For PULLING OUT, friction acts upward (adds to required surface tension).
# =============================================================================

def friction_force_lbf(survey:          List[SurveyPoint],
                       string_specs:    StringSpecs,
                       tool_specs:      ToolstringSpecs,
                       tubing_specs:    TubingSpecs,
                       fluid_profile:   FluidProfile,
                       mu:              float,
                       md_ft:           float,
                       step_ft:         float,
                       operating_mode:  str) -> float:
    """
    Cumulative mechanical friction from surface to md_ft using soft-string model.

    Integrates element-by-element from surface → md_ft in steps of `step_ft`.
    Returns the total drag magnitude [lbf] (sign applied externally by caller).
    """
    total_friction = 0.0
    depths = np.arange(0.0, md_ft + step_ft, step_ft)
    depths[-1] = min(depths[-1], md_ft)   # don't overshoot TD

    for i in range(1, len(depths)):
        d_lo = depths[i - 1]
        d_hi = depths[i]
        ds   = d_hi - d_lo
        if ds <= 0:
            continue

        d_mid = 0.5 * (d_lo + d_hi)

        # Fluid density at midpoint
        rho_mid = interpolate_profile(survey, fluid_profile.density_ppg, d_mid)
        rho_lbf_ft3 = rho_mid * PPG_TO_LBF_FT3

        # Buoyed weight per unit length of string at midpoint [lbf/ft]
        d_str_ft = string_specs.diameter_inches / 12.0
        a_str    = (PI / 4.0) * d_str_ft**2
        w_buoy_per_ft = (string_specs.mass_per_ft_lbm
                         - rho_lbf_ft3 * a_str)   # [lbf/ft]

        # Inclination at hi and lo end of segment [deg → rad]
        inc_lo_rad = math.radians(get_inclination_at_md(survey, d_lo))
        inc_hi_rad = math.radians(get_inclination_at_md(survey, d_hi))
        inc_mid_rad = 0.5 * (inc_lo_rad + inc_hi_rad)
        d_inc_rad  = inc_hi_rad - inc_lo_rad        # change in inclination

        # Axial tension at this element (simplified: weight of string below)
        # Use buoyed weight from this depth to md_ft as approximate axial load
        remaining_depth = md_ft - d_mid
        F_axial = (string_specs.mass_per_ft_lbm * remaining_depth
                   + tool_specs.dry_weight_lbf
                   - buoyancy_force_lbf(string_specs, tool_specs,
                                        remaining_depth,
                                        interpolate_profile(survey,
                                                            fluid_profile.density_ppg,
                                                            d_mid)))
        F_axial = max(F_axial, 0.0)   # tension can't be negative in running-in

        # Normal force per unit length [lbf/ft]
        # Gravity component (inclination): w · sin(inc)
        # Curvature component: F · |Δinc/Δs|
        N_gravity  = w_buoy_per_ft * math.sin(inc_mid_rad)
        N_curvature = abs(F_axial * d_inc_rad / ds) if ds > 0 else 0.0
        N_elem     = math.sqrt(N_gravity**2 + N_curvature**2)   # [lbf/ft]

        # Rugosity amplification factor (Moody-style correction for tubing roughness)
        # ε/D dimensionless; rugosity adds ~5-15% to normal force empirically
        eps_D = tubing_specs.rugosity_inches / tubing_specs.id_inches
        rug_factor = 1.0 + 12.0 * eps_D   # linear approximation

        # Cumulative friction for this element
        dF = mu * N_elem * ds * rug_factor
        total_friction += dF

    return total_friction


# =============================================================================
# SECTION 9 — FLUID DRAG (HYDRODYNAMIC) MODEL
#
#  Two contributions:
#
#  (a) SKIN (viscous) DRAG on the string and tool outer surface:
#      F_skin = τ_w · A_wetted
#      τ_w = f · (ρ v² / 2)   [Fanning friction factor, f]
#      f ≈ 16/Re  (laminar)  or  Blasius: f = 0.079 Re^(-0.25) (turbulent)
#      Re = ρ v D / μ   (velocity = running speed relative to fluid)
#
#  (b) FORM (pressure) DRAG on the toolstring blunt body:
#      F_form = Cd · (ρ v² / 2) · A_tool_frontal
#
#  Both are direction-sensitive: drag opposes motion.
# =============================================================================
LBF_PER_PSI_IN2 = 1.0   # 1 psi × 1 in² = 1 lbf  (by definition)
FT_MIN_TO_FT_S  = 1.0 / 60.0


def fluid_drag_lbf(string_specs:   StringSpecs,
                   tool_specs:     ToolstringSpecs,
                   tubing_specs:   TubingSpecs,
                   md_ft:          float,
                   avg_density_ppg: float,
                   avg_viscosity_cp: float,
                   running_speed_fpm: float) -> float:
    """
    Total hydrodynamic drag [lbf] on the moving string + toolstring.
    Sign convention: magnitude returned; caller applies direction.
    """
    v_fps  = running_speed_fpm * FT_MIN_TO_FT_S          # ft/s
    if v_fps <= 0.0:
        return 0.0

    rho_slug_ft3 = (avg_density_ppg * 7.4805) / G_FT_S2  # slug/ft³
    mu_lbf_s_ft2 = avg_viscosity_cp * 2.0885e-5           # lbf·s/ft² (1 cP = 2.0885e-5 lbsf/ft²)

    # ---- (a) Skin drag on STRING ----
    d_str_ft = string_specs.diameter_inches / 12.0
    Re_str   = rho_slug_ft3 * v_fps * d_str_ft / mu_lbf_s_ft2 if mu_lbf_s_ft2 > 0 else 1e6
    f_str    = (16.0 / Re_str if Re_str < 2300
                else 0.079 * Re_str**(-0.25))              # Blasius approx
    tau_w_str    = f_str * 0.5 * rho_slug_ft3 * v_fps**2  # lbf/ft²
    A_wet_str_ft2 = PI * d_str_ft * md_ft                  # lateral surface [ft²]
    F_skin_str   = tau_w_str * A_wet_str_ft2               # [lbf]

    # ---- (b) Skin drag on TOOL outer surface ----
    d_tool_ft    = tool_specs.od_inches / 12.0
    Re_tool      = rho_slug_ft3 * v_fps * d_tool_ft / mu_lbf_s_ft2 if mu_lbf_s_ft2 > 0 else 1e6
    f_tool       = (16.0 / Re_tool if Re_tool < 2300
                    else 0.079 * Re_tool**(-0.25))
    tau_w_tool   = f_tool * 0.5 * rho_slug_ft3 * v_fps**2
    A_wet_tool   = PI * d_tool_ft * tool_specs.length_ft
    F_skin_tool  = tau_w_tool * A_wet_tool

    # ---- (c) Form drag on TOOL frontal area ----
    A_front_ft2  = (PI / 4.0) * d_tool_ft**2
    q_dyn        = 0.5 * rho_slug_ft3 * v_fps**2          # dynamic pressure [lbf/ft²]
    F_form_tool  = tool_specs.drag_coefficient * q_dyn * A_front_ft2

    return F_skin_str + F_skin_tool + F_form_tool


# =============================================================================
# SECTION 10 — PRESSURE PISTON FORCE
#
#  The stuffing box (surface pressure control equipment) seals around the
#  line. The live wellhead pressure acts on the cross-sectional area of the
#  line entering the wellbore, creating an upward (ejection) force:
#
#    F_piston = WHP [psi] × A_line [in²]
#
#  This is a CONSTANT upward force independent of depth, but must be
#  overcome by the surface tension at all times.
# =============================================================================

def piston_force_lbf(string_specs: StringSpecs,
                     whp_psi:       float) -> float:
    """
    Upward piston force on the line at surface stuffing box [lbf].
    """
    return whp_psi * string_specs.area_in2   # psi × in² = lbf


# =============================================================================
# SECTION 11 — SAFETY LIMIT CALCULATOR
#
#  Maximum Safe Tension = min(weaklink_rating, breaking_strength) × SF
#
#  This is the ABSOLUTE CEILING on surface tension at ANY depth.
#  Headroom = max_safe_tension - required_surface_tension
# =============================================================================

def max_safe_tension_lbf(string_specs:  StringSpecs,
                         tool_specs:    ToolstringSpecs,
                         safety_factor: float) -> float:
    """
    The lower of (weaklink_rating, breaking_strength) × safety_factor.
    This is the hard ceiling for applied surface tension.
    """
    governing_limit = min(tool_specs.weaklink_rating_lbf,
                          string_specs.breaking_strength_lbf)
    return governing_limit * safety_factor


# =============================================================================
# SECTION 12 — MAIN ANALYSIS ENGINE
# =============================================================================

def analyze(survey:      List[SurveyPoint],
            fluid:       FluidProfile,
            tubing:      TubingSpecs,
            tool:        ToolstringSpecs,
            string:      StringSpecs,
            ops:         OperationalParams) -> List[DepthResult]:
    """
    Core depth-by-depth force balance engine.

    Iterates from surface → TD in ops.step_ft increments.
    At each step, computes all forces and derives the maximum safe tension.

    Returns a list of DepthResult objects (one per depth step).
    """
    results: List[DepthResult] = []

    # Pre-compute the hard ceiling (does not change with depth)
    max_safe = max_safe_tension_lbf(string, tool, ops.safety_factor)

    # Sign convention:
    #   Running-in  → string weight acts DOWN; friction acts DOWN (adding to string weight)
    #   Pulling-out → string weight acts DOWN; friction acts UP   (opposing upward motion)
    running_in = (ops.operating_mode.lower() == "running_in")

    depths = np.arange(0.0, ops.target_depth_ft + ops.step_ft, ops.step_ft)
    depths[-1] = min(depths[-1], ops.target_depth_ft)  # clamp to exact TD

    for depth in depths:
        # ----- Survey interpolation -----
        tvd  = get_tvd_at_md(survey, depth)
        inc  = get_inclination_at_md(survey, depth)

        # ----- Average fluid density & viscosity from surface to here -----
        mds = [s.md for s in survey]
        avg_density = float(np.mean(
            np.interp(np.linspace(0, depth, max(2, int(depth / ops.step_ft) + 1)),
                      mds, fluid.density_ppg)))
        avg_viscosity = float(np.mean(
            np.interp(np.linspace(0, depth, max(2, int(depth / ops.step_ft) + 1)),
                      mds, fluid.viscosity_cp)))

        # ----- 1. Effective (buoyed) weight -----
        w_str_air, w_tool_air, w_net = effective_weight_lbf(
            string, tool, depth, avg_density)
        buoy = buoyancy_force_lbf(string, tool, depth, avg_density)

        # ----- 2. Mechanical friction -----
        f_mech = friction_force_lbf(
            survey, string, tool, tubing, fluid,
            ops.friction_coeff, depth, ops.step_ft, ops.operating_mode)

        # ----- 3. Hydrodynamic drag -----
        f_hydro = fluid_drag_lbf(
            string, tool, tubing, depth,
            avg_density, avg_viscosity, ops.running_speed_fpm)

        # ----- 4. Pressure piston -----
        f_piston = piston_force_lbf(string, fluid.whp_psi)

        # ----- Force summation -----
        # Downward forces: string weight + tool weight (minus buoyancy)
        total_down = w_net   # net effective weight (buoyancy already subtracted)

        # Resistance forces depend on direction
        # Running-in:  friction aids gravity (both down) → surface tension can be ZERO
        #              (the surface equipment only needs to BRAKE, not support)
        #              But piston always pushes up → must be overcome by tension.
        # Pulling-out: friction + piston oppose upward pull → add to required tension.
        if running_in:
            # Surface tension T_surface must balance piston (string can free-fall if T=0)
            # Required surface tension = max(0, piston - net_weight + friction)
            # (if the string is heavy enough, it will run in on its own with T≥0)
            required_tension = max(0.0,
                                   f_piston - total_down + f_mech + f_hydro)
        else:
            # Pulling out: must overcome weight + piston + friction + hydro
            required_tension = total_down + f_piston + f_mech + f_hydro

        total_resistance = f_mech + f_hydro + f_piston

        headroom = max_safe - required_tension

        # Status classification
        if headroom < 0:
            status = "CRITICAL"
        elif headroom < 0.10 * max_safe:
            status = "WARNING"
        else:
            status = "OK"

        results.append(DepthResult(
            md_ft                    = float(depth),
            tvd_ft                   = tvd,
            inclination_deg          = inc,
            string_weight_air_lbf    = w_str_air,
            tool_weight_air_lbf      = w_tool_air,
            buoyancy_lbf             = buoy,
            friction_lbf             = f_mech,
            fluid_drag_lbf           = f_hydro,
            piston_force_lbf         = f_piston,
            total_downward_force_lbf = total_down,
            total_resistance_lbf     = total_resistance,
            required_surface_tension_lbf = required_tension,
            max_safe_tension_lbf     = max_safe,
            headroom_lbf             = headroom,
            status                   = status,
        ))

    return results


# =============================================================================
# SECTION 13 — REPORT GENERATOR
# =============================================================================

def print_report(results: List[DepthResult],
                 string:  StringSpecs,
                 tool:    ToolstringSpecs,
                 ops:     OperationalParams) -> None:
    """
    Prints a formatted tabular report to stdout.
    Highlights WARNING and CRITICAL rows.
    """
    print("\n" + "=" * 110)
    print("  WELLBORE INTERVENTION STRING FORCE ANALYZER — OUTPUT REPORT")
    print(f"  Mode: {ops.operating_mode.upper()}   "
          f"Safety Factor: {ops.safety_factor:.0%}   "
          f"Breaking Str: {string.breaking_strength_lbf:,.0f} lbf   "
          f"Weaklink: {tool.weaklink_rating_lbf:,.0f} lbf")
    print("=" * 110)
    print(f"  {'MD(ft)':>8} {'TVD(ft)':>8} {'Inc(°)':>7} "
          f"{'W_air(lbf)':>12} {'Buoy(lbf)':>10} {'Frict(lbf)':>11} "
          f"{'Hydro(lbf)':>11} {'Piston(lbf)':>12} "
          f"{'Req T(lbf)':>11} {'MaxSafe(lbf)':>13} {'Headrm(lbf)':>12} {'STATUS':>9}")
    print("-" * 110)

    for r in results:
        flag = ""
        if r.status == "CRITICAL":
            flag = "  *** CRITICAL ***"
        elif r.status == "WARNING":
            flag = "  !! WARNING !!"

        total_air = r.string_weight_air_lbf + r.tool_weight_air_lbf

        print(f"  {r.md_ft:>8.0f} {r.tvd_ft:>8.0f} {r.inclination_deg:>7.1f} "
              f"{total_air:>12.1f} {r.buoyancy_lbf:>10.1f} {r.friction_lbf:>11.1f} "
              f"{r.fluid_drag_lbf:>11.1f} {r.piston_force_lbf:>12.1f} "
              f"{r.required_surface_tension_lbf:>11.1f} {r.max_safe_tension_lbf:>13.1f} "
              f"{r.headroom_lbf:>12.1f} {r.status:>9}{flag}")

    print("=" * 110)

    # Summary statistics
    critical_depths = [r.md_ft for r in results if r.status == "CRITICAL"]
    warning_depths  = [r.md_ft for r in results if r.status == "WARNING"]
    min_headroom    = min(r.headroom_lbf for r in results)
    min_hr_depth    = next(r.md_ft for r in results
                           if r.headroom_lbf == min_headroom)

    print(f"\n  SUMMARY:")
    print(f"    Min headroom : {min_headroom:,.1f} lbf  at MD = {min_hr_depth:.0f} ft")
    if critical_depths:
        print(f"    CRITICAL zones: MD = {critical_depths[0]:.0f} – {critical_depths[-1]:.0f} ft "
              f"({len(critical_depths)} steps)")
    else:
        print(f"    No CRITICAL zones detected.")
    if warning_depths:
        print(f"    WARNING zones : MD = {warning_depths[0]:.0f} – {warning_depths[-1]:.0f} ft "
              f"({len(warning_depths)} steps)")
    print()


# =============================================================================
# SECTION 14 — OPTIONAL PLOT
# =============================================================================

def plot_results(results: List[DepthResult], filename: str = "force_analysis.png") -> None:
    """
    Generates a depth-vs-force plot (saved to file).
    """
    if not _PLOT_AVAILABLE:
        print("  [INFO] matplotlib not available — skipping plot.")
        return

    mds        = [r.md_ft                       for r in results]
    req_t      = [r.required_surface_tension_lbf for r in results]
    max_safe_t = [r.max_safe_tension_lbf          for r in results]
    headroom   = [r.headroom_lbf                  for r in results]
    friction   = [r.friction_lbf                  for r in results]
    buoyancy   = [r.buoyancy_lbf                  for r in results]
    hydro      = [r.fluid_drag_lbf                for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(14, 9), sharey=True)
    fig.suptitle("Wellbore Intervention String Force Analyzer", fontsize=14, fontweight="bold")

    # ---- Left panel: Forces vs depth ----
    ax = axes[0]
    ax.plot(req_t,      mds, "b-",  linewidth=2,   label="Required Surface Tension")
    ax.plot(max_safe_t, mds, "r--", linewidth=1.5, label="Max Safe Tension (limit)")
    ax.fill_betweenx(mds, req_t, max_safe_t,
                     where=[h >= 0 for h in headroom],
                     alpha=0.15, color="green", label="Safe envelope")
    ax.fill_betweenx(mds, req_t, max_safe_t,
                     where=[h < 0 for h in headroom],
                     alpha=0.3, color="red", label="Exceedance zone")
    ax.set_xlabel("Force [lbf]")
    ax.set_ylabel("Measured Depth [ft]")
    ax.set_title("Surface Tension vs Depth")
    ax.invert_yaxis()
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.5)

    # ---- Right panel: Force components ----
    ax2 = axes[1]
    ax2.plot(friction, mds, "m-",  linewidth=1.5, label="Mechanical Friction")
    ax2.plot(buoyancy, mds, "c-",  linewidth=1.5, label="Buoyancy")
    ax2.plot(hydro,    mds, "g-",  linewidth=1.5, label="Fluid Drag")
    ax2.axvline(x=results[0].piston_force_lbf, color="orange", linestyle=":",
                linewidth=1.5, label=f"Piston Force ({results[0].piston_force_lbf:.0f} lbf)")
    ax2.set_xlabel("Force [lbf]")
    ax2.set_title("Force Components vs Depth")
    ax2.invert_yaxis()
    ax2.legend(fontsize=8)
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    print(f"  [INFO] Plot saved to: {filename}")


# =============================================================================
# SECTION 15 — EXAMPLE SCENARIO (Self-contained demo)
# =============================================================================

def build_example_inputs() -> Tuple[List[SurveyPoint], FluidProfile,
                                    TubingSpecs, ToolstringSpecs,
                                    StringSpecs, OperationalParams]:
    """
    Constructs a representative deviated well scenario:
      - 10,000 ft vertical section, then 30° build, then tangent to 15,000 ft MD
      - Live well with 0.9 sg oil, WHP = 500 psi
      - 2-3/8" tubing
      - 0.092" slickline
    """

    # ---- Deviation Survey ----
    survey_data = [
        # MD,    TVD,    Inc, Az
        (    0,      0,   0.0,  0),
        ( 2000,   2000,   0.0,  0),
        ( 4000,   4000,   0.0,  0),
        ( 6000,   6000,   0.0,  0),
        ( 8000,   8000,   0.0,  0),
        (10000,  10000,   0.0,  0),   # KOP
        (10500,  10488,   8.0,  90),  # build (6°/100ft)
        (11000,  10952,  18.0,  90),
        (11500,  11361,  28.0,  90),
        (12000,  11695,  38.0,  90),  # hold 38° tangent
        (13000,  12460,  38.0,  90),
        (14000,  13225,  38.0,  90),
        (15000,  13990,  38.0,  90),  # TD
    ]
    survey = [SurveyPoint(md=r[0], tvd=r[1], inclination=r[2], azimuth=r[3])
              for r in survey_data]

    # ---- Fluid profile (oil column with gas cap near surface) ----
    n_pts = len(survey)
    # Density linearly increases with depth (gas → oil → brine)
    densities_ppg  = [6.0, 6.5, 7.0, 7.2, 7.5, 7.8,
                      7.8, 7.9, 7.9, 7.9, 8.0, 8.0, 8.1]
    viscosities_cp = [1.0, 1.2, 1.5, 2.0, 2.5, 3.0,
                      3.0, 3.2, 3.5, 3.5, 4.0, 4.0, 4.2]

    fluid = FluidProfile(
        density_ppg   = densities_ppg[:n_pts],
        viscosity_cp  = viscosities_cp[:n_pts],
        whp_psi       = 500.0,    # 500 psi wellhead pressure
        bhp_psi       = 4200.0,   # ~4200 psi bottomhole pressure
    )

    # ---- Tubing ----
    tubing = TubingSpecs(
        id_inches       = 1.995,    # 2-3/8" EUE tubing
        rugosity_inches = 0.002,    # moderate scale/corrosion
    )

    # ---- Toolstring ----
    tool = ToolstringSpecs(
        od_inches            = 1.500,   # 1.5" OD tools
        length_ft            = 25.0,    # 25 ft toolstring
        dry_weight_lbf       = 120.0,   # 120 lbf in air
        weaklink_rating_lbf  = 2500.0,  # weaklink at 2500 lbf
        drag_coefficient     = 1.2,
    )

    # ---- String (0.092" slickline) ----
    # Typical 0.092" HS steel slickline: ~0.028 lbm/ft, MBS ~3000 lbf
    string = StringSpecs(
        diameter_inches       = 0.092,
        mass_per_ft_lbm       = 0.028,
        breaking_strength_lbf = 3000.0,
        string_type           = "slickline",
    )

    # ---- Operational parameters ----
    ops = OperationalParams(
        target_depth_ft   = 15000.0,
        step_ft           = 100.0,      # 100 ft steps for this demo
        running_speed_fpm = 60.0,
        safety_factor     = 0.85,
        friction_coeff    = 0.25,
        operating_mode    = "pulling_out",  # most demanding: pulling out
    )

    return survey, fluid, tubing, tool, string, ops


# =============================================================================
# SECTION 16 — ENTRY POINT
# =============================================================================

def main() -> None:
    print("\n  Wellbore Intervention String Force Analyzer")
    print("  Building example inputs...")

    survey, fluid, tubing, tool, string, ops = build_example_inputs()

    print(f"  Running analysis: {ops.operating_mode.upper()}  "
          f"TD = {ops.target_depth_ft:.0f} ft  Step = {ops.step_ft:.0f} ft")

    results = analyze(survey, fluid, tubing, tool, string, ops)

    print_report(results, string, tool, ops)
    plot_results(results, filename="force_analysis.png")

    print("  Analysis complete.\n")
    return results


if __name__ == "__main__":
    main()
