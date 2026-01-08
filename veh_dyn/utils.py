# veh_dyn/utils.py

import numpy as np
import matplotlib.pyplot as plt


def plot_quarter_response(sol, title="Quarter-car response"):
    t = sol.t
    z_s = sol.y[0, :]
    z_u = sol.y[2, :]

    fig, axs = plt.subplots(3, 1, figsize=(6, 8), sharex=True)

    axs[0].plot(t, z_s, label="z_s (sprung)")
    axs[0].plot(t, z_u, label="z_u (unsprung)")
    axs[0].set_ylabel("z [m]")
    axs[0].legend()
    axs[0].grid(True)

    # velocities
    axs[1].plot(t, sol.y[1, :], label="z_s_dot")
    axs[1].plot(t, sol.y[3, :], label="z_u_dot")
    axs[1].set_ylabel("dz/dt [m/s]")
    axs[1].legend()
    axs[1].grid(True)

    # approximate body accel
    dt = t[1] - t[0]
    z_s_ddot = np.gradient(np.gradient(z_s, dt), dt)
    axs[2].plot(t, z_s_ddot, label="z_s_ddot")
    axs[2].set_ylabel("z_s_ddot [m/s²]")
    axs[2].set_xlabel("time [s]")
    axs[2].grid(True)

    fig.suptitle(title)
    fig.tight_layout()
    return fig, axs


def plot_half_response(sol, title="Half-car response"):
    t = sol.t
    z_s = sol.y[0, :]
    theta = sol.y[2, :]
    z_uf = sol.y[4, :]
    z_ur = sol.y[6, :]

    fig, axs = plt.subplots(3, 1, figsize=(6, 8), sharex=True)

    axs[0].plot(t, z_s, label="z_s (body heave)")
    axs[0].set_ylabel("z_s [m]")
    axs[0].grid(True)

    axs[1].plot(t, theta)
    axs[1].set_ylabel("theta [rad]")
    axs[1].grid(True)

    axs[2].plot(t, z_uf, label="z_uf (front)")
    axs[2].plot(t, z_ur, label="z_ur (rear)")
    axs[2].set_ylabel("unsprung z [m]")
    axs[2].set_xlabel("time [s]")
    axs[2].legend()
    axs[2].grid(True)

    fig.suptitle(title)
    fig.tight_layout()
    return fig, axs


def plot_full_body_response(sol, title="Full-car body response"):
    t = sol.t
    z_s = sol.y[2, :]
    phi = sol.y[6, :]
    theta = sol.y[7, :]

    fig, axs = plt.subplots(3, 1, figsize=(6, 8), sharex=True)

    axs[0].plot(t, z_s)
    axs[0].set_ylabel("z_s [m]")
    axs[0].grid(True)

    axs[1].plot(t, phi)
    axs[1].set_ylabel("roll φ [rad]")
    axs[1].grid(True)

    axs[2].plot(t, theta)
    axs[2].set_ylabel("pitch θ [rad]")
    axs[2].set_xlabel("time [s]")
    axs[2].grid(True)

    fig.suptitle(title)
    fig.tight_layout()
    return fig, axs

def add_quasistatic_lateral_load_transfer(t, F_fl0, F_fr0, F_rl0, F_rr0, params, ay_profile, h_cg):
    """
    Take baseline vertical suspension forces (from your model) and add quasi-static lateral 
    load transfer due to Ay(t) at CG height h_cg.
    
    Convenion: +y is LEFT. If ay > 0 (accelerating left), LEFT wheels get MORE normal load.
    """

    ay = np.array([ay_profile(ti) for ti in t], dtype=float)

    # baseline axle totals from model forces
    Ff0 = F_fl0 + F_fr0
    Fr0 = F_rl0 + F_rr0

    # roll stiffness poxy from springs (simple, consistent with "toy" lab model)
    # Kphi_axle = sum(k_i*(track/2)^2) for that axle
    Kphi_f = (params.k_s_fl + params.k_s_fr) * (params.t_f/2)**2
    Kphi_r = (params.k_s_rl + params.k_s_rr) * (params.t_r/2)**2
    Kphi_tot = Kphi_f + Kphi_r

    # roll moment demand
    Mx = params.m_s * ay * h_cg

    