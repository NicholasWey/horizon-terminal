"""The disk as a 2D fluid on the polar grid (log r, psi).

State per cell: surface density rho, temperature T, radial velocity u, and w, the
azimuthal velocity *relative to a circular orbit* (v_psi = v_K(r) + w).

Each step:
  1. Orbital transport (FARGO). Every ring is shifted along psi by exactly
     Omega(r) dt using the Fourier shift theorem. Bulk orbital motion therefore
     costs no numerical smearing, however fast the inner disk spins.
  2. Residual transport by (u, w): first-order upwind.
  3. Forces, in the frame of the circular orbit (derivation in MATH.md):
        du/dt = (2 v_K w + w^2) / r - c_s^2 d ln(rho/rho0)/dr            + planet
        dw/dt = -u kappa^2/(2 Omega) - u w / r - c_s^2 d ln(rho/rho0)/(r dpsi) + planet
     c_s^2 = (H/R)^2 v_K^2 (T / T_0): hot gas pushes harder.
  4. Continuity (rho shrinks where the flow diverges), compressional heating,
     cooling toward the disk temperature, slow refill toward the baseline disk,
     accretion inside the ISCO, and a weak random stir standing in for the
     magnetorotational turbulence that real disks have.
"""

import math

import numpy as np

from world import (N_PSI, N_R, R_ISCO, _blur, disk_temperature, grid_radii, v_circ)

F = np.float32


def baseline_density(r):
    """Surface density of the quiet disk. Times T^4 it gives the thin-disk
    emissivity r^-3 (1 - sqrt(6/r)), with a faint outer extension and a trace
    of gas everywhere."""
    r = np.asarray(r, dtype=float)
    core = np.clip(1.0 - np.sqrt(R_ISCO / np.maximum(r, R_ISCO)), 0.0, None) / 0.1427
    inner = np.clip((r - R_ISCO + 0.3) / 0.6, 0.0, 1.0)
    outer = np.exp(-(np.maximum(r - 13.0, 0.0) / 7.0) ** 2)
    return core * inner * outer + 0.02


# rho * T^4 * EMIS = 1 at the emissivity peak (r = 8.17, where rho0 = 1)
EMIS = 1.0 / (R_ISCO / 8.17) ** 3


def _smooth(f, c):
    """f + c * (mean of the four neighbours - f): wraps in psi, clamps in r."""
    up = np.vstack([f[:1], f[:-1]])
    dn = np.vstack([f[1:], f[-1:]])
    nb = 0.25 * (up + dn + np.roll(f, 1, axis=1) + np.roll(f, -1, axis=1))
    return f + F(c) * (nb - f)


class Fluid:
    H_OVER_R = 0.07          # disk thickness: sets the sound speed
    DAMP = 500.0             # velocity perturbations decay on this time scale
    REFILL = 2500.0          # density relaxes back to the quiet disk on this one
    COOL = 120.0             # temperature relaxes back on this one
    SMOOTH_V = 0.2           # grid-scale smoothing per step (numerical viscosity)
    SMOOTH_S = 0.08          # ... and for density and temperature
    STIR = 0.022             # turbulent forcing, in units of c_s per time
    DRIFT = -0.002           # slow inward (viscous) accretion speed
    PLANET_MASS = 2.5e-4
    MAX_STEP = 1.25

    def __init__(self, rng):
        self.rng = rng
        r1 = grid_radii()
        self.r1 = r1
        r = r1[:, None]
        self.r = r.astype(F)
        self.dpsi = 2 * math.pi / N_PSI
        rc = np.maximum(r1, 3.05)
        vK = v_circ(rc)
        self.vK = vK[:, None].astype(F)
        om = vK / rc
        # Inside the ISCO gas plunges, keeping the angular momentum it had at the
        # ISCO: L = 6 v_c(6), so Omega = L / r^2.
        L_isco = R_ISCO * float(v_circ(R_ISCO))
        om = np.where(r1 < R_ISCO, L_isco / r1**2, om)
        self.om = om[:, None]
        # kappa^2 / (2 Omega) = (1/r) d(r v_K)/dr  (the epicyclic coefficient)
        self.kfac = (np.gradient(rc * vK, r1) / r1)[:, None].astype(F)
        self.cs2_0 = ((self.H_OVER_R * vK) ** 2)[:, None].astype(F)
        self.inside = (r1 < R_ISCO)[:, None]
        self.rho0 = baseline_density(r1)[:, None].astype(F)
        # Turbulence lives where the disk is; the thin gas outside stays calm.
        self.stir_w = np.clip(self.rho0 / 0.5, 0.0, 1.0).astype(F)
        # Sponge on the outermost rings: relax to the quiet state so nothing
        # reflects or piles up against the edge of the grid.
        sponge = np.clip((r1 - 0.8 * r1[-1]) / (0.2 * r1[-1]), 0.0, 1.0) ** 2
        self.sponge = (sponge / 40.0)[:, None].astype(F)
        self.T0 = disk_temperature(r1)[:, None].astype(F)
        self.dr_m = np.diff(r1, prepend=r1[0] - (r1[1] - r1[0]))[:, None].astype(F)
        self.dr_p = np.diff(r1, append=r1[-1] + (r1[-1] - r1[-2]))[:, None].astype(F)

        psi = (np.arange(N_PSI) + 0.5) * self.dpsi
        self.sin = np.sin(psi)[None, :].astype(F)
        self.cos = np.cos(psi)[None, :].astype(F)
        self.X = (r * self.sin).astype(F)
        self.Z = (r * self.cos).astype(F)
        self.k = np.arange(N_PSI // 2 + 1)
        # Gentle spectral filter: removes grid-scale ringing from the Fourier shift.
        self.lowpass = np.exp(-(self.k / (0.4 * N_PSI)) ** 8)

        self.bank = [self._noise() for _ in range(8)]
        self.rho = (self.rho0 * (1.0 + 0.35 * self._noise())).astype(F)
        self.rho = np.maximum(self.rho, F(0.01))
        self.T = np.broadcast_to(self.T0, (N_R, N_PSI)).astype(F).copy()
        self.u = np.zeros((N_R, N_PSI), F)
        self.w = np.zeros((N_R, N_PSI), F)

    def _noise(self):
        n = self.rng.standard_normal((N_R, N_PSI))
        for _ in range(9):
            n = _blur(n)
        n = (n + np.roll(n, 4, axis=1) + np.roll(n, -4, axis=1)) / 3.0
        # Zero mean on every ring: rotating the field can't change a ring's average,
        # so any leftover mean would push that ring the same way every step.
        n -= n.mean(axis=1, keepdims=True)
        return (n / max(n.std(), 1e-9)).astype(F)

    # ----------------------------------------------------------------- step
    def step(self, dt, planet_xz=None):
        n = max(1, int(math.ceil(dt / self.MAX_STEP)))
        h = dt / n
        for _ in range(n):
            self._orbit(h)
            self._dynamics(F(h), planet_xz)

    def _orbit(self, h):
        """Shift every ring by Omega(r) h along psi: exact, via the shift theorem."""
        s = self.om * h / self.dpsi                                   # cells, per ring
        phase = (np.exp(-2j * math.pi * self.k[None, :] * s / N_PSI) * self.lowpass)
        phase = phase.astype(np.complex64)
        for name in ("rho", "T", "u", "w"):
            f = getattr(self, name)
            g = np.fft.irfft(np.fft.rfft(f, axis=1) * phase, n=N_PSI, axis=1)
            setattr(self, name, g.astype(F))

    def _dynamics(self, h, planet_xz):
        r, dpsi = self.r, F(self.dpsi)
        rho, T, u, w = self.rho, self.T, self.u, self.w

        # Transport velocities: residual flow plus the slow accretion drift; inside
        # the ISCO the gas plunges. The plunge starts across the disk's inner edge
        # (r = 6.6 down to 6) rather than at zero speed exactly at r = 6: otherwise the
        # drift piles gas up in the last stable cell, the only way to carry the
        # same mass flux (rho * U * r) through a tiny U. Clamped to the CFL limit.
        edge = np.clip((F(R_ISCO + 0.6) - r) / F(0.6), F(0.0), F(1.0))
        plunge = -(F(0.03) * edge + F(0.06) * np.maximum(F(R_ISCO) - r, F(0.0)))
        U = u + F(self.DRIFT) + plunge
        U = np.clip(U, -0.9 * self.dr_m / h, 0.9 * self.dr_p / h)
        W = np.clip(w, -0.9 * r * dpsi / h, 0.9 * r * dpsi / h)

        def upwind(f):
            fm = np.vstack([f[:1], f[:-1]])
            fp = np.vstack([f[1:], f[-1:]])
            dfr = np.where(U > 0, (f - fm) / self.dr_m, (fp - f) / self.dr_p)
            dfp = np.where(W > 0, f - np.roll(f, 1, axis=1), np.roll(f, -1, axis=1) - f)
            return f - h * (U * dfr + W * dfp / (r * dpsi))

        # Divergence of the residual flow (drives continuity and heating)
        ru = r * U
        div = (np.gradient(ru, self.r1, axis=0) / r
               + (np.roll(W, -1, axis=1) - np.roll(W, 1, axis=1)) / (2 * r * dpsi))
        div = np.where(self.inside, F(0.0), np.clip(div, -0.4 / h, 0.4 / h))

        # Pressure, relative to the quiet disk (which is in equilibrium by construction)
        lr = np.log(np.maximum(rho, F(1e-4)) / self.rho0)
        cs2 = self.cs2_0 * np.clip(T / self.T0, 0.3, 4.0)
        dlr_r = np.gradient(lr, self.r1, axis=0)
        dlr_p = (np.roll(lr, -1, axis=1) - np.roll(lr, 1, axis=1)) / (2 * r * dpsi)

        a_r = (2 * self.vK * w + w * w) / r - cs2 * dlr_r
        a_w = -u * self.kfac - u * w / r - cs2 * dlr_p
        # Inside the ISCO no orbit is stable and nothing holds the gas up: it falls.
        a_r = np.where(self.inside, F(0.0), a_r)
        a_w = np.where(self.inside, F(0.0), a_w)

        if planet_xz is not None:
            dx = self.X - F(planet_xz[0])
            dz = self.Z - F(planet_xz[1])
            d2 = dx * dx + dz * dz + F(1.5 ** 2)
            g = F(-self.PLANET_MASS) / (d2 * np.sqrt(d2))
            ax, az = g * dx, g * dz
            a_r += ax * self.sin + az * self.cos
            a_w += ax * self.cos - az * self.sin

        # Turbulent stir: a random smooth field, randomly rotated
        i, j = self.rng.integers(0, len(self.bank), 2)
        sh = int(self.rng.integers(0, N_PSI))
        sign = F(1.0 if self.rng.random() < 0.5 else -1.0)
        amp = F(self.STIR) * np.sqrt(self.cs2_0) * self.stir_w * sign
        a_r += amp * np.roll(self.bank[i], sh, axis=1)
        a_w += amp * np.roll(self.bank[j], -sh, axis=1)

        rho_n = upwind(rho) * (1 - h * div)
        # Adiabatic compression (gamma = 5/3): squeezed gas heats, expanding gas cools.
        T_n = upwind(T) * (1 - h * F(2.0 / 3.0) * div)
        T_n += (self.T0 - T_n) * (h / F(self.COOL))
        u_n = (upwind(u) + h * a_r) * F(1 - h / self.DAMP)
        w_n = (upwind(w) + h * a_w) * F(1 - h / self.DAMP)

        # Inside the ISCO there are no stable orbits: no pressure support, just infall.
        u_n = np.where(self.inside, F(0.0), u_n)
        w_n = np.where(self.inside, F(0.0), w_n)
        rho_n = np.where(self.inside, rho_n * np.exp(-h * (F(R_ISCO) - r) / F(25.0)), rho_n)
        rho_n += (self.rho0 - rho_n) * (h / F(self.REFILL))
        rho_n[0] = self.rho0[0]                   # the horizon swallows whatever arrives
        k = np.minimum(h * self.sponge, F(1.0))
        rho_n += (self.rho0 - rho_n) * k
        T_n += (self.T0 - T_n) * k
        u_n *= 1 - k
        w_n *= 1 - k

        # Damp grid-scale (checkerboard) noise. Central differences on a collocated
        # grid leave that mode undamped; this removes ~2c of it per step and barely
        # touches anything a few cells wide. Density and temperature are smoothed
        # as departures from the equilibrium disk, so the smoothing can't wear down
        # the disk's own steep inner edge (and pump mass into it).
        rho_n = self.rho0 + _smooth(rho_n - self.rho0, self.SMOOTH_S)
        T_n = self.T0 + _smooth(T_n - self.T0, self.SMOOTH_S)
        u_n = _smooth(u_n, self.SMOOTH_V)
        w_n = _smooth(w_n, self.SMOOTH_V)

        self.rho = np.clip(rho_n, 0.005, 40.0).astype(F)
        self.T = np.clip(T_n, 0.0, 1.6).astype(F)
        self.u = np.clip(u_n, -0.3, 0.3).astype(F)
        self.w = np.clip(w_n, -0.3, 0.3).astype(F)

    # -------------------------------------------------------------- forcing
    def _blob(self, x, z, sigma, along=None, stretch=1.0):
        dx = self.X - F(x)
        dz = self.Z - F(z)
        if along is not None:
            ex, ez = along
            a = dx * ex + dz * ez
            c = -dx * ez + dz * ex
            q = (a / (sigma * stretch)) ** 2 + (c / sigma) ** 2
        else:
            q = (dx * dx + dz * dz) / (sigma * sigma)
        return np.where(q < 16, np.exp(-0.5 * q), 0.0).astype(F)

    def deposit(self, x, z, vx, vz, amount, heat, sigma=0.8, along=None, stretch=1.0):
        """Add gas with its own velocity and temperature. Velocities and temperature
        mix by mass with what is already there."""
        dm = F(amount) * self._blob(x, z, sigma, along, stretch)
        ub = F(vx) * self.sin + F(vz) * self.cos
        wb = F(vx) * self.cos - F(vz) * self.sin - self.vK
        tot = self.rho + dm
        self.u = (self.rho * self.u + dm * ub) / tot
        self.w = np.clip((self.rho * self.w + dm * wb) / tot, -0.3, 0.3)
        self.T = (self.rho * self.T + dm * F(heat)) / tot
        self.rho = tot

    def push(self, x, z, ax, az, sigma=0.7, heat=0.0):
        """Push the gas (an engine plume): a velocity kick, plus a little heat."""
        g = self._blob(x, z, sigma)
        self.u += g * (F(ax) * self.sin + F(az) * self.cos)
        self.w += g * (F(ax) * self.cos - F(az) * self.sin)
        if heat:
            self.T += g * F(heat)

    def heat_inner(self, amount):
        """A flare: a burst of heating near the inner edge."""
        self.T += F(amount) * np.exp(-(self.r - F(R_ISCO)) / F(2.5)).astype(F) * (self.r > R_ISCO)

    @property
    def total_mass(self):
        cell = self.r * self.r * (np.log(self.r1[1] / self.r1[0])) * self.dpsi
        return float(np.sum(self.rho * cell))
