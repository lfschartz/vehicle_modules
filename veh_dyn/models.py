"""
models.py

Quarter-car, half-car, and full-planar vehicle models.

STUDENTS:
    - You may IMPORT from this file (via `import vehicle_dynamics`),
      but you should NOT edit it.

INSTRUCTORS:
    - All model physics lives here; simulation wrappers and plotting
      live in the other helper files.
"""

from dataclasses import dataclass, replace
from typing import Callable, Optional, Dict, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# TYPE ALIASES
# ---------------------------------------------------------------------------

# For quarter/half car: road(t) -> (z_r, z_r_dot)
RoadProfile1D = Callable[[float, float, float], Tuple[float, float]]

# For full car: functions used inside FullParams are height-only, but the
# helper `_call_road` below allows both f(t) and f(t, x, y).
RoadHeightFunc = Callable[..., float]


# ---------------------------------------------------------------------------
# QUARTER-CAR MODEL
# ---------------------------------------------------------------------------

@dataclass
class QuarterCarParams:
    m_s: float  # sprung mass [kg]
    m_u: float  # unsprung mass [kg]
    k_s: float  # suspension stiffness [N/m]
    c_s: float  # suspension damping [N·s/m]
    k_t: float  # tire stiffness [N/m]
    c_t: float = 0.0  # optional tire damping [N·s/m]
    g: float = 9.81   # gravitational acceleration [m/s²]



def quarter_car_rhs(
    t: float,
    y: np.ndarray,
    params: QuarterCarParams,
    road: RoadProfile1D,
) -> np.ndarray:
    """
    2-DOF quarter-car model: y = [z_s, z_s_dot, z_u, z_u_dot].

    z_s, z_u are absolute vertical positions (upwards positive).
    Gravity is included so that the static-sag solution is an equilibrium.
    """
    z_s, z_s_dot, z_u, z_u_dot = y
    try:
        z_r, z_r_dot = road(t, 0.0, 0.0)
    except TypeError:
        z_r, z_r_dot = road(t)

    # Suspension and tire deflections
    x_s = z_s - z_u
    x_s_dot = z_s_dot - z_u_dot

    x_t = z_u - z_r
    x_t_dot = z_u_dot - z_r_dot

    # Forces (positive upwards on each mass)
    F_s = -params.k_s * x_s - params.c_s * x_s_dot
    F_t = -params.k_t * x_t - params.c_t * x_t_dot

    g = params.g

    # Sprung mass: m_s z_s_ddot = F_s - m_s g
    z_s_ddot = (F_s - params.m_s * g) / params.m_s

    # Unsprung mass: m_u z_u_ddot = -F_s + F_t - m_u g
    z_u_ddot = (-F_s + F_t - params.m_u * g) / params.m_u

    return np.array([z_s_dot, z_s_ddot, z_u_dot, z_u_ddot])

# ---------------------------------------------------------------------------
# QUARTER-CAR STATIC SAG
# ---------------------------------------------------------------------------

def compute_quarter_static_sag(p: QuarterCarParams):
    """
    Compute static equilibrium (sag) for the 2-DOF quarter-car.

    Unknowns: z_s, z_u  (absolute vertical positions, upwards positive)

    Sprung mass equilibrium:
        k_s (z_u - z_s) = m_s g

    Unsprung mass equilibrium:
        k_t (0 - z_u) - k_s (z_u - z_s) = m_u g

    (Tire contact assumed at z_r = 0.)
    Returns
    -------
    z_s_eq, z_u_eq : floats
        Static positions of sprung and unsprung masses.
    """
    m_s, m_u = p.m_s, p.m_u
    k_s, k_t = p.k_s, p.k_t
    g = p.g

    # Write as A @ [z_s, z_u]^T = b
    # 1)  k_s (z_u - z_s) = m_s g       ->  -k_s z_s + k_s z_u = m_s g
    # 2)  -k_t z_u - k_s (z_u - z_s) = m_u g
    #     ->  k_s z_s - (k_s + k_t) z_u = m_u g
    A = np.array([
        [-k_s,      k_s],
        [ k_s, -(k_s + k_t)],
    ], dtype=float)

    b = np.array([m_s * g, m_u * g], dtype=float)

    z_s_eq, z_u_eq = np.linalg.solve(A, b)
    return float(z_s_eq), float(z_u_eq)


# ---------------------------------------------------------------------------
# HALF-CAR MODEL (HEAVE + PITCH)
# ---------------------------------------------------------------------------

@dataclass
class HalfCarParams:
    m_s: float
    I_yy: float       # pitch inertia [kg·m²]
    a_f: float        # CG -> front axle [m]
    a_r: float        # CG -> rear axle [m]
    k_sf: float
    c_sf: float
    k_sr: float
    c_sr: float
    m_uf: float
    m_ur: float
    k_tf: float
    k_tr: float
    c_tf: float = 0.0
    c_tr: float = 0.0
    g: float = 9.81


def half_car_rhs(
    t: float,
    y: np.ndarray,
    params: HalfCarParams,
    road_front: RoadProfile1D,
    road_rear: RoadProfile1D,
) -> np.ndarray:
    """
    Half-car heave + pitch with two unsprung masses.

    State vector:
        y = [z_s, z_s_dot, theta, theta_dot, z_uf, z_uf_dot, z_ur, z_ur_dot]

    Sign convention:
        - z positive UP
        - theta positive = nose UP (front down, rear up)
    """
    (
        z_s,
        z_s_dot,
        theta,
        theta_dot,
        z_uf,
        z_uf_dot,
        z_ur,
        z_ur_dot,
    ) = y

    try:
        z_rf, z_rf_dot = road_front(t, 0.0, 0.0)
        z_rr, z_rr_dot = road_rear(t, 0.0, 0.0)
    except TypeError:
        z_rf, z_rf_dot = road_front(t)
        z_rr, z_rr_dot = road_rear(t)

    # Body vertical position and velocity at front/rear suspension points
    z_sf = z_s - theta * params.a_f
    z_sr = z_s + theta * params.a_r

    z_sf_dot = z_s_dot - theta_dot * params.a_f
    z_sr_dot = z_s_dot + theta_dot * params.a_r

    # Suspension deflections (body - unsprung)
    x_sf = z_sf - z_uf
    x_sr = z_sr - z_ur
    x_sf_dot = z_sf_dot - z_uf_dot
    x_sr_dot = z_sr_dot - z_ur_dot

    # Tire deflections (unsprung - road)
    x_tf = z_uf - z_rf
    x_tr = z_ur - z_rr
    x_tf_dot = z_uf_dot - z_rf_dot
    x_tr_dot = z_ur_dot - z_rr_dot

    # Suspension forces (on body, upwards)
    F_sf = -params.k_sf * x_sf - params.c_sf * x_sf_dot
    F_sr = -params.k_sr * x_sr - params.c_sr * x_sr_dot

    # Tire forces (on unsprung, upwards)
    F_tf = -params.k_tf * x_tf - params.c_tf * x_tf_dot
    F_tr = -params.k_tr * x_tr - params.c_tr * x_tr_dot

    g = params.g

    # Body equations of motion
    z_s_ddot = (F_sf + F_sr - params.m_s * g) / params.m_s
    theta_ddot = (-F_sf * params.a_f + F_sr * params.a_r) / params.I_yy

    # Unsprung mass equations of motion
    #   m_uf z_uf_ddot = -F_sf + F_tf - m_uf g
    #   m_ur z_ur_ddot = -F_sr + F_tr - m_ur g
    z_uf_ddot = (-F_sf + F_tf - params.m_uf * g) / params.m_uf
    z_ur_ddot = (-F_sr + F_tr - params.m_ur * g) / params.m_ur

    return np.array(
        [
            z_s_dot,      # dz_s/dt
            z_s_ddot,     # d(z_s_dot)/dt
            theta_dot,    # dtheta/dt   (FIXED: was theta)
            theta_ddot,   # d(theta_dot)/dt
            z_uf_dot,     # dz_uf/dt
            z_uf_ddot,    # d(z_uf_dot)/dt
            z_ur_dot,     # dz_ur/dt
            z_ur_ddot,    # d(z_ur_dot)/dt
        ]
    )



# ---------------------------------------------------------------------------
# FULL PLANAR MODEL — HELPERS FROM ORIGINAL FILE
# ---------------------------------------------------------------------------

def _scalar(x) -> float:
    a = np.asarray(x)
    if a.shape == ():
        return float(a)
    return float(a.reshape(-1)[0])

def _tire_force(delta, k_t: float, compression_only: bool, eps: float):
    """
    Vertical tire force on the UNSPRUNG mass.

    delta = z_unsprung - z_road
    delta > 0 => tire compressed => pushes UP on unsprung mass

    If compression_only=True: clamp smoothly/harshly so the tire cannot pull downward.
    """
    delta = _scalar(ddelta)
    k_t = float(k_t)
    eps = float(eps)

    if not compression_only:
        return k_t * delta

    if eps > 0.0:
        # smooth max(delta, 0)
        return k_t * 0.5 * (delta + np.sqrt(delta * delta + eps * eps))

    return k_t * delta if delta > 0.0 else 0.0



def _rot_body_to_world(phi, th, psi):
    """
    ZYX (yaw-pitch-roll) rotation.
    world_vec = R_bw @ body_vec
    """
    cphi, sphi = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(th), np.sin(th)
    cpsi, spsi = np.cos(psi), np.sin(psi)

    Rz = np.array([[cpsi, -spsi, 0.0],
                   [spsi,  cpsi, 0.0],
                   [0.0,   0.0,  1.0]])
    Ry = np.array([[ cth, 0.0, sth],
                   [ 0.0, 1.0, 0.0],
                   [-sth, 0.0, cth]])
    Rx = np.array([[1.0, 0.0,  0.0],
                   [0.0, cphi, -sphi],
                   [0.0, sphi,  cphi]])

    return Rz @ Ry @ Rx


def _call_road(func, t: float, x_w: float = None, y_w: float = None):
    """
    Robust road helper for the full-car model.

    Accepts road profiles that may be:
      - f(t) -> z
      - f(t, x, y) -> z
      - f(t) -> (z, z_dot)
      - functions that themselves return functions, tuples, or numpy arrays.

    Always returns a plain float road height z_r.
    """
    if func is None:
        return 0.0

    # First call the profile with/without x,y
    try:
        val = func(t, x_w, y_w)
    except TypeError:
        val = func(t)

    # Keep cleaning up until it's a scalar
    while True:
        # (z, z_dot) or any tuple/list -> keep only the first entry
        if isinstance(val, (tuple, list)):
            val = val[0]
            continue

        # numpy scalar / array
        if isinstance(val, np.ndarray):
            val = val.ravel()[0]
            continue

        # function returning something else (common for nested profiles)
        if callable(val):
            val = val(t)
            continue

        break  # no more wrapping to peel off

    return float(val)

RoadProfile1D: Callable[[float, float, float], float] 

@dataclass
class FullParams:
    # ==========================================================
    # Sprung mass (vehicle body)
    # ==========================================================
    m_s: float
    I_xx: float
    I_yy: float
    I_zz: float

    # ==========================================================
    # Unsprung masses
    # ==========================================================
    m_ufl: float
    m_ufr: float
    m_url: float
    m_urr: float

    # ==========================================================
    # Suspension parameters (per corner)
    # Force on body: F = k_s * defl + c_s * defl_dot
    # ==========================================================
    k_s_fl: float
    c_s_fl: float

    k_s_fr: float
    c_s_fr: float

    k_s_rl: float
    c_s_rl: float

    k_s_rr: float
    c_s_rr: float

    # ==========================================================
    # Tire vertical stiffness (per corner)
    # ==========================================================
    k_t_fl: float
    k_t_fr: float
    k_t_rl: float
    k_t_rr: float

    # ==========================================================
    # Geometry
    # ==========================================================
    l_f: float     # CG → front axle
    l_r: float     # CG → rear axle
    t_f: float     # front track width
    t_r: float     # rear track width

    # ==========================================================
    # Road profile functions
    # ==========================================================
    z_r_fl_func: RoadProfile1D
    z_r_fr_func: RoadProfile1D
    z_r_rl_func: RoadProfile1D
    z_r_rr_func: RoadProfile1D

    # ==========================================================
    # Constants
    # ==========================================================
    g: float = 9.81

    # ==========================================================
    # Tire modeling options
    # ==========================================================
    compression_only_tires: bool = True
    tire_hinge_eps: float = 0.0

    # ==========================================================
    # Optional tire / driver forces callback
    #   returns:
    #       {"FL": (Fx, Fy, Mz), ...}
    # ==========================================================
    tire_forces_cb: Optional[
        Callable[[float, np.ndarray, "FullParams"],
            Dict[str, Tuple[float, float, float]]
        ]
    ] = None

    # ==========================================================
    # Optional prescribed longitudinal acceleration
    # ==========================================================
    ax_profile: Optional[Callable[[float], float]] = None
    ay_profile: Optional[Callable[[float], float]] = None
    h_cg: float = 0.5

    # ==========================================================
    # Feature flags (used by full_planar_rhs)
    # ==========================================================
    use_xy_translation: bool    = True
    use_heave: bool             = True
    use_roll: bool              = True
    use_pitch: bool             = True
    use_yaw: bool               = True
    use_unsprung: bool          = True
    use_tire_vertical: bool     = True

    # ==========================================================
    # EQUILIBRIUM GEOMETRY
    #
    # These are NOT state variables.
    # They define the zero-force reference lengths of springs/tires.
    #
    # Filled by compute_static_equilibrium()
    # ==========================================================
    z_s_eq: float   = 0.0

    z_ufl_eq: float = 0.0
    z_ufr_eq: float = 0.0
    z_url_eq: float = 0.0
    z_urr_eq: float = 0.0

    zr_fl_eq: float = 0.0
    zr_fr_eq: float = 0.0
    zr_rl_eq: float = 0.0
    zr_rr_eq: float = 0.0



def _corner_kinematics(x_s, y_s, z_s,
                       u, v, w,
                       phi, th, psi,
                       p_b, q_b, r_b,
                       p: FullParams):
    """
    From body state -> corner world positions & vertical velocities.
    """
    R_bw = _rot_body_to_world(phi, th, psi)

    r_fl_b = np.array([ p.l_f,  +p.t_f/2, 0.0])
    r_fr_b = np.array([ p.l_f,  -p.t_f/2, 0.0])
    r_rl_b = np.array([-p.l_r,  +p.t_r/2, 0.0])
    r_rr_b = np.array([-p.l_r,  -p.t_r/2, 0.0])

    p_cg_w = np.array([x_s, y_s, z_s])

    v_b = np.array([u, v, w])
    v_cg_w = R_bw @ v_b

    omega_b = np.array([p_b, q_b, r_b])
    omega_w = R_bw @ omega_b

    p_fl_w = p_cg_w + R_bw @ r_fl_b
    p_fr_w = p_cg_w + R_bw @ r_fr_b
    p_rl_w = p_cg_w + R_bw @ r_rl_b
    p_rr_w = p_cg_w + R_bw @ r_rr_b

    z_s_fl, z_s_fr = p_fl_w[2], p_fr_w[2]
    z_s_rl, z_s_rr = p_rl_w[2], p_rr_w[2]

    z_s_fl_dot = (v_cg_w + np.cross(omega_w, R_bw @ r_fl_b))[2]
    z_s_fr_dot = (v_cg_w + np.cross(omega_w, R_bw @ r_fr_b))[2]
    z_s_rl_dot = (v_cg_w + np.cross(omega_w, R_bw @ r_rl_b))[2]
    z_s_rr_dot = (v_cg_w + np.cross(omega_w, R_bw @ r_rr_b))[2]

    xy_fl = (p_fl_w[0], p_fl_w[1])
    xy_fr = (p_fr_w[0], p_fr_w[1])
    xy_rl = (p_rl_w[0], p_rl_w[1])
    xy_rr = (p_rr_w[0], p_rr_w[1])

    return (
        R_bw,
        (r_fl_b, r_fr_b, r_rl_b, r_rr_b),
        (z_s_fl, z_s_fr, z_s_rl, z_s_rr),
        (z_s_fl_dot, z_s_fr_dot, z_s_rl_dot, z_s_rr_dot),
        (xy_fl, xy_fr, xy_rl, xy_rr),
    )


def _suspension_forces(
    z_s_fl, z_s_fr, z_s_rl, z_s_rr,
    z_s_fl_dot, z_s_fr_dot, z_s_rl_dot, z_s_rr_dot,
    z_ufl, z_ufl_dot, z_ufr, z_ufr_dot,
    z_url, z_url_dot, z_urr, z_urr_dot,
    p
):
    """
    Vertical suspension forces at each corner.

    Convention:
    - z is positive UP.
    - d_corner := (z_s_corner - z_u_corner) - (z_s_eq - z_u_eq)
      is the *incremental* relative displacement from equilibrium.
    - The physical spring force on the body must be RESTORING:
        F_on_body = -k * d - c * d_dot
      (so if the body moves up relative to the wheel, the spring pulls it down).
    """

    def _scalar(x):
        arr = np.asarray(x)
        if arr.shape == ():
            return float(arr)
        return float(arr.reshape(-1)[0])

    z_s_fl = _scalar(z_s_fl); z_s_fr = _scalar(z_s_fr); z_s_rl = _scalar(z_s_rl); z_s_rr = _scalar(z_s_rr)
    z_s_fl_dot = _scalar(z_s_fl_dot); z_s_fr_dot = _scalar(z_s_fr_dot); z_s_rl_dot = _scalar(z_s_rl_dot); z_s_rr_dot = _scalar(z_s_rr_dot)

    z_ufl = _scalar(z_ufl); z_ufr = _scalar(z_ufr); z_url = _scalar(z_url); z_urr = _scalar(z_urr)
    z_ufl_dot = _scalar(z_ufl_dot); z_ufr_dot = _scalar(z_ufr_dot); z_url_dot = _scalar(z_url_dot); z_urr_dot = _scalar(z_urr_dot)

    # equilibrium relative “rest lengths”
    L0_fl = float(p.z_s_eq - p.z_ufl_eq)
    L0_fr = float(p.z_s_eq - p.z_ufr_eq)
    L0_rl = float(p.z_s_eq - p.z_url_eq)
    L0_rr = float(p.z_s_eq - p.z_urr_eq)

    # incremental relative displacements about equilibrium
    d_fl = (z_s_fl - z_ufl) - L0_fl
    d_fr = (z_s_fr - z_ufr) - L0_fr
    d_rl = (z_s_rl - z_url) - L0_rl
    d_rr = (z_s_rr - z_urr) - L0_rr

    # relative velocities
    d_fl_dot = (z_s_fl_dot - z_ufl_dot)
    d_fr_dot = (z_s_fr_dot - z_ufr_dot)
    d_rl_dot = (z_s_rl_dot - z_url_dot)
    d_rr_dot = (z_s_rr_dot - z_urr_dot)

    # RESTORING spring-damper forces on the body
    F_s_fl = -(p.k_s_fl * d_fl + p.c_s_fl * d_fl_dot)
    F_s_fr = -(p.k_s_fr * d_fr + p.c_s_fr * d_fr_dot)
    F_s_rl = -(p.k_s_rl * d_rl + p.c_s_rl * d_rl_dot)
    F_s_rr = -(p.k_s_rr * d_rr + p.c_s_rr * d_rr_dot)

    return float(F_s_fl), float(F_s_fr), float(F_s_rl), float(F_s_rr)


def _heave_roll_pitch_moments(
    F_s_fl, F_s_fr, F_s_rl, F_s_rr,
    R_bw,
    r_fl_b, r_fr_b, r_rl_b, r_rr_b,
    p: FullParams
):
    """
    Convert 4 vertical suspension forces into:
    - net BODY force (in body axes)
    - net BODY moment

    We do NOT subtract m_s*g here; gravity is added later in body dynamics.
    """
    ez_w = np.array([0.0, 0.0, 1.0])
    F_fl_w = F_s_fl * ez_w
    F_fr_w = F_s_fr * ez_w
    F_rl_w = F_s_rl * ez_w
    F_rr_w = F_s_rr * ez_w

    # net vertical in WORLD
    Fz_body_w = (F_s_fl + F_s_fr + F_s_rl + F_s_rr)

    # moments in WORLD about CG
    M_tot_w = (
        np.cross(R_bw @ r_fl_b, F_fl_w)
        + np.cross(R_bw @ r_fr_b, F_fr_w)
        + np.cross(R_bw @ r_rl_b, F_rl_w)
        + np.cross(R_bw @ r_rr_b, F_rr_w)
    )

    # to body frame
    F_body_b = R_bw.T @ np.array([0.0, 0.0, Fz_body_w])
    M_tot_b = R_bw.T @ M_tot_w
    return F_body_b, M_tot_b


def _unsprung_dynamics(
    F_s_fl, F_s_fr, F_s_rl, F_s_rr,
    z_r_fl, z_r_fr, z_r_rl, z_r_rr,
    z_ufl, z_ufr, z_url, z_urr,
    p: FullParams
):
    """
    Unsprung dynamics consistent with *incremental* suspension model.

    Assumptions:
      - F_s_* is UP on body (incremental about equilibrium).
      - Therefore, force on unsprung from suspension is (-F_s_*).
      - Tire force is computed incrementally about equilibrium contact.
      - Gravity is not included here (it is absorbed into equilibrium).
    """

    def tire_force_inc(zr, zu, kt, zr_eq, zu_eq):
        # incremental compression about equilibrium
        q_inc = (zr - zu) - (zr_eq - zu_eq)   # positive => more compression than equilibrium

        if p.compression_only_tires:
            if p.tire_hinge_eps > 0.0:
                # smooth max(q,0)
                q_inc = 0.5 * (q_inc + np.sqrt(q_inc*q_inc + p.tire_hinge_eps*p.tire_hinge_eps))
            else:
                q_inc = q_inc if q_inc.any() > 0.0 else 0.0

        return kt * q_inc  # UP on unsprung (incremental)

    Ft_fl = tire_force_inc(z_r_fl, z_ufl, p.k_t_fl, p.zr_fl_eq, p.z_ufl_eq)
    Ft_fr = tire_force_inc(z_r_fr, z_ufr, p.k_t_fr, p.zr_fr_eq, p.z_ufr_eq)
    Ft_rl = tire_force_inc(z_r_rl, z_url, p.k_t_rl, p.zr_rl_eq, p.z_url_eq)
    Ft_rr = tire_force_inc(z_r_rr, z_urr, p.k_t_rr, p.zr_rr_eq, p.z_urr_eq)

    # Newton: m z_dd = (tire UP) + (suspension on unsprung) = Ft + (-F_s)
    z_ufl_dd = (Ft_fl - F_s_fl) / p.m_ufl
    z_ufr_dd = (Ft_fr - F_s_fr) / p.m_ufr
    z_url_dd = (Ft_rl - F_s_rl) / p.m_url
    z_urr_dd = (Ft_rr - F_s_rr) / p.m_urr

    return _scalar(z_ufl_dd), _scalar(z_ufr_dd), _scalar(z_url_dd), _scalar(z_urr_dd)


def _body_trans_dynamics(F_body_b, M_tot_b,
                         u, v, w,
                         phi, th, psi,
                         p_b, q_b, r_b,
                         p,
                         ax_extra: float = 0.0,
                         ay_extra: float = 0.0):
    """
    Body translation & rotation.

    IMPORTANT: If your suspension forces are incremental about equilibrium
    (Step 3), then DO NOT apply gravity here for vertical equilibrium.
    We still include gravity for completeness if you want, but you should
    set it to zero (or handle it consistently).
    """

    def _scalar(x):
        arr = np.asarray(x)
        if arr.shape == ():
            return float(arr)
        return float(arr.reshape(-1)[0])

    u   = _scalar(u);   v   = _scalar(v);   w   = _scalar(w)
    p_b = _scalar(p_b); q_b = _scalar(q_b); r_b = _scalar(r_b)

    v_b = np.array([u, v, w], dtype=float)
    omega_b = np.array([p_b, q_b, r_b], dtype=float)

    # If you are using incremental forces about equilibrium, set gravity contribution to zero:
    g_b = np.array([0.0, 0.0, 0.0], dtype=float)

    v_b_dot = (F_body_b + p.m_s * g_b - np.cross(omega_b, p.m_s * v_b)) / p.m_s

    # optional prescribed longitudinal accel
    if ax_extra != 0.0:
        M_tot_b = np.asarray(M_tot_b, dtype=float).copy()
        M_tot_b[1] += p.m_s * ax_extra *p.h_cg

    if ay_extra != 0.0:
        v_b_dot[1] += float(ay_extra)

    I_b = np.diag([p.I_xx, p.I_yy, p.I_zz])
    omega_b_dot = np.linalg.solve(I_b, (M_tot_b - np.cross(omega_b, I_b @ omega_b)))

    return v_b_dot, omega_b_dot


# ---------------------------------------------------------------------------
# FULL-VEHICLE STATIC EQUILIBRIUM (VERTICAL)
# ---------------------------------------------------------------------------


def compute_static_equilibrium(p):
    """
    Compute static equilibrium for the vertical subsystem (heave + 4 unsprung)
    on a flat/constant road height at each corner.

    Model assumptions for equilibrium:
    - velocities = 0, rates = 0
    - phi = theta = psi = 0
    - suspension forces are handled incrementally about (z_s_eq, z_u_eq)
      so that the incremental suspension force is 0 at equilibrium
    - tire forces support both sprung + unsprung weights

    Returns:
        x0_static (20,) for the full planar model state layout.
    """

    # road heights at equilibrium (evaluate at t=0, x=y=0)
    # If your road functions ignore x,y, this is fine. If they use x,y,
    # this sets equilibrium at the origin.
   
    zr_fl = _call_road(p.z_r_fl_func, 0.0, 0.0, 0.0)
    zr_fr = _call_road(p.z_r_fl_func, 0.0, 0.0, 0.0)
    zr_rl = _call_road(p.z_r_fl_func, 0.0, 0.0, 0.0)
    zr_rr = _call_road(p.z_r_fl_func, 0.0, 0.0, 0.0)

    # store road equilibrium heights
    p.zr_fl_eq = zr_fl; p.zr_fr_eq = zr_fr; p.zr_rl_eq = zr_rl; p.zr_rr_eq = zr_rr

    # distribute sprung weight equally (simple, consistent with phi=theta=0 equilibrium)
    W_s = p.m_s * p.g
    F_s_eq = 0.25 * W_s  # upward tire contribution passed through suspension at equilibrium

    # each unsprung weight
    W_ufl = p.m_ufl * p.g
    W_ufr = p.m_ufr * p.g
    W_url = p.m_url * p.g
    W_urr = p.m_urr * p.g

    # tire forces at equilibrium must support sprung share + each unsprung
    Ft_fl = F_s_eq + W_ufl
    Ft_fr = F_s_eq + W_ufr
    Ft_rl = F_s_eq + W_url
    Ft_rr = F_s_eq + W_urr

    # tire deflection: Ft = k_t * (zr - zu)   for compression-only, ensure positive compression
    # => (zr - zu) = Ft / k_t  => zu = zr - Ft/k_t
    z_ufl_eq = zr_fl - Ft_fl / p.k_t_fl
    z_ufr_eq = zr_fr - Ft_fr / p.k_t_fr
    z_url_eq = zr_rl - Ft_rl / p.k_t_rl
    z_urr_eq = zr_rr - Ft_rr / p.k_t_rr

    # choose a reasonable suspension “ride height” offset:
    # We only need *relative* offsets for the incremental model; pick z_s_eq so that
    # mean suspension deflection is ~0 at equilibrium (i.e., z_s_eq - z_u_eq set by L0).
    #
    # A simple robust choice: set z_s_eq equal to the average unsprung position plus a nominal gap.
    # If you have a desired static suspension length L0_nom, use it; otherwise use 0.
    L0_nom = 0.0
    z_s_eq = float(np.mean([z_ufl_eq, z_ufr_eq, z_url_eq, z_urr_eq]) + L0_nom)

    # store equilibrium
    p.z_s_eq = float(z_s_eq)
    p.z_ufl_eq = float(z_ufl_eq); p.z_ufr_eq = float(z_ufr_eq)
    p.z_url_eq = float(z_url_eq); p.z_urr_eq = float(z_urr_eq)

    # build x0_static (20-state layout)
    x0 = np.zeros(20, dtype=float)
    x0[0] = 0.0  # x_s
    x0[1] = 0.0  # y_s
    x0[2] = p.z_s_eq  # z_s

    x0[3:6] = 0.0  # u,v,w
    x0[6:9] = 0.0  # phi,theta,psi
    x0[9:12] = 0.0 # p,q,r

    x0[12] = p.z_ufl_eq; x0[13] = 0.0
    x0[14] = p.z_ufr_eq; x0[15] = 0.0
    x0[16] = p.z_url_eq; x0[17] = 0.0
    x0[18] = p.z_urr_eq; x0[19] = 0.0

    return x0


def full_planar_rhs(t: float, x: np.ndarray, p: FullParams) -> np.ndarray:
    """
    RHS for the 20-state full planar vehicle model.

    State layout:
      0:3   world position of CG    (x_s, y_s, z_s)
      3:6   body-frame velocity     (u, v, w)
      6:9   Euler angles            (phi, theta, psi)
      9:12  body rates              (p, q, r)
      12:14 front-left unsprung     (z_ufl, z_ufl_dot)
      14:16 front-right unsprung    (z_ufr, z_ufr_dot)
      16:18 rear-left unsprung      (z_url, z_url_dot)
      18:20 rear-right unsprung     (z_urr, z_urr_dot)
    """
    x = np.asarray(x, dtype=float)

    x_s, y_s, z_s   = x[0:3]
    u, v, w         = x[3:6]
    phi, th, psi    = x[6:9]
    p_b, q_b, r_b   = x[9:12]

    z_ufl, z_ufl_dot = x[12], x[13]
    z_ufr, z_ufr_dot = x[14], x[15]
    z_url, z_url_dot = x[16], x[17]
    z_urr, z_urr_dot = x[18], x[19]

    # --- NEW: make sure angles and rates are plain scalars, not tiny arrays ---
    def _scalar(val):
        arr = np.asarray(val)
        if arr.shape == ():        # already scalar
            return float(arr)
        return float(arr.reshape(-1)[0])

    phi  = _scalar(phi)
    th   = _scalar(th)
    psi  = _scalar(psi)
    p_b  = _scalar(p_b)
    q_b  = _scalar(q_b)
    r_b  = _scalar(r_b)
    # --------------------------------------------------------------------------

    (R_bw,
     (r_fl_b, r_fr_b, r_rl_b, r_rr_b),
     (z_s_fl, z_s_fr, z_s_rl, z_s_rr),
     (z_s_fl_dot, z_s_fr_dot, z_s_rl_dot, z_s_rr_dot),
     ((x_fl_w, y_fl_w),
      (x_fr_w, y_fr_w),
      (x_rl_w, y_rl_w),
      (x_rr_w, y_rr_w))
     ) = _corner_kinematics(
        x_s, y_s, z_s,
        u, v, w,
        phi, th, psi,
        p_b, q_b, r_b,
        p
    )

    # road heights at corners
    z_r_fl = p.z_r_fl_func(t , x_fl_w, y_fl_w)
    z_r_fr = p.z_r_fr_func( t, x_fr_w, y_fr_w)
    z_r_rl = p.z_r_rl_func( t, x_rl_w, y_rl_w)
    z_r_rr = p.z_r_rr_func( t, x_rr_w, y_rr_w)

    # suspension forces
    F_s_fl, F_s_fr, F_s_rl, F_s_rr = _suspension_forces(
        z_s_fl, z_s_fr, z_s_rl, z_s_rr,
        z_s_fl_dot, z_s_fr_dot, z_s_rl_dot, z_s_rr_dot,
        z_ufl, z_ufl_dot, z_ufr, z_ufr_dot,
        z_url, z_url_dot, z_urr, z_urr_dot,
        p
    )

    # convert to net body force/moment (gravity not subtracted here)
    F_body_b, M_tot_b = _heave_roll_pitch_moments(
        F_s_fl, F_s_fr, F_s_rl, F_s_rr,
        R_bw,
        r_fl_b, r_fr_b, r_rl_b, r_rr_b,
        p
    )

    # optional extra forces from tire_forces_cb
    if p.tire_forces_cb is not None:
        tf = p.tire_forces_cb(t, x, p)
        for tag, r_b_corner in zip(["FL", "FR", "RL", "RR"],
                                   [r_fl_b, r_fr_b, r_rl_b, r_rr_b]):
            if tag in tf:
                Fx, Fy, Mz = tf[tag]
                F_add = np.array([Fx, Fy, 0.0], dtype=float)
                F_body_b += F_add
                M_tot_b += np.cross(r_b_corner, F_add) + np.array([0.0, 0.0, Mz], dtype=float)

    # prescribed longitudinal accel
    ax_extra = p.ax_profile(t) if p.ax_profile is not None else 0.0
    ay_extra = p.ay_profile(t) if p.ay_profile is not None else 0.0
    if ay_extra != 0.0:
        M_tot_b = M_tot_b + np.array([p.m_s * ay_extra * p.h_cg, 0.0, 0.0], dtype=float)
    # body accelerations
    v_b_dot, omega_b_dot = _body_trans_dynamics(
        F_body_b, M_tot_b,
        u, v, w,
        phi, th, psi,
        p_b, q_b, r_b,
        p,
        ax_extra=ax_extra,
        ay_extra=ay_extra,
    )

    # kinematics
    p_dot_w = _rot_body_to_world(phi, th, psi) @ np.array([u, v, w], dtype=float)

    cth = np.cos(th); sth = np.sin(th)
    cphi = np.cos(phi); sphi = np.sin(phi)

    if abs(cth) <1e-8:
        cth = 1e-8 * np.sign(cth if cth != 0 else 1.0)

    T = np.array([
        [1.0, sphi*sth/cth, cphi*sth/cth],
        [0.0, cphi,        -sphi       ],
        [0.0, sphi/cth,     cphi/cth   ]
    ], dtype=float)
    euler_dot = T @ np.array([p_b, q_b, r_b], dtype=float)

    # unsprung dynamics
    if p.use_unsprung:
        z_ufl_dd, z_ufr_dd, z_url_dd, z_urr_dd = _unsprung_dynamics(
            F_s_fl, F_s_fr, F_s_rl, F_s_rr,
            z_r_fl, z_r_fr, z_r_rl, z_r_rr,
            z_ufl, z_ufr, z_url, z_urr,
            p
        )
    else:
        z_ufl_dd = z_ufr_dd = z_url_dd = z_urr_dd = 0.0

    # apply feature flags
    if not p.use_xy_translation:
        p_dot_w[0] = 0.0; p_dot_w[1] = 0.0
    if not p.use_heave:
        p_dot_w[2] = 0.0; v_b_dot[2] = 0.0
    if not p.use_roll:
        euler_dot[0] = 0.0; omega_b_dot[0] = 0.0
    if not p.use_pitch:
        euler_dot[1] = 0.0; omega_b_dot[1] = 0.0
    if not p.use_yaw:
        euler_dot[2] = 0.0; omega_b_dot[2] = 0.0

    # pack derivative
    x_dot = np.zeros_like(x)
    x_dot[0:3] = p_dot_w
    x_dot[3:6] = v_b_dot
    x_dot[6:9] = euler_dot
    x_dot[9:12] = omega_b_dot

    x_dot[12] = z_ufl_dot
    x_dot[13] = z_ufl_dd
    x_dot[14] = z_ufr_dot
    x_dot[15] = z_ufr_dd
    x_dot[16] = z_url_dot
    x_dot[17] = z_url_dd
    x_dot[18] = z_urr_dot
    x_dot[19] = z_urr_dd

    return x_dot


# Optional alias if you want to keep your old name around
full_rhs = full_planar_rhs
