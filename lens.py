"""Schwarzschild light bending for a fixed camera, read from a lookup table.

Units: G = c = M = 1. Horizon at r = 2, photon sphere at r = 3, ISCO at r = 6.

Every light ray stays in one plane through the hole. In that plane, with
u = 1/r and phi the polar angle, the ray obeys (derivation in MATH.md):

    d2u/dphi2 = 3 u^2 - u

A ray leaving the camera at distance r_cam is fixed by a single number, its
impact parameter b. So the equation is integrated once for a grid of b values,
and every screen cell reads its path off that table.
"""

import numpy as np

U_HORIZON = 0.5                  # u at r = 2
B_CRIT = 3.0 * np.sqrt(3.0)      # rays with b below this fall in


class LensTable:
    """u(b, phi) for rays that start at r_cam heading inward."""

    # b reaches 90: a screen offset x at the hole's distance is a ray of impact
    # parameter b = x / sqrt(1 + (x / r_cam)^2), and fully zoomed out (0.25) the
    # corners sit at x ~ 117, b ~ 84. Same spacing as before (0.025).
    def __init__(self, r_cam, b_max=90.0, n_b=3600, phi_max=3.0 * np.pi,
                 n_phi=1536, max_step=0.004):
        self.r_cam = float(r_cam)
        self.b = np.linspace(0.02, b_max, n_b)
        self.b0 = self.b[0]
        self.db = self.b[1] - self.b[0]
        self.phi = np.linspace(0.0, phi_max, n_phi)
        self.dphi = self.phi[1]
        self.phi_max = phi_max
        self._integrate(max_step)

    def _integrate(self, max_step):
        b = self.b
        n_b, n_phi = len(b), len(self.phi)
        u0 = 1.0 / self.r_cam
        # First integral: (du/dphi)^2 = 1/b^2 - u^2 + 2u^3. Inbound means du/dphi > 0.
        u = np.full(n_b, u0)
        w = np.sqrt(np.maximum(1.0 / b**2 - u0**2 + 2.0 * u0**3, 0.0))

        table = np.empty((n_b, n_phi))
        table[:, 0] = u
        alive = np.ones(n_b, dtype=bool)
        captured = np.zeros(n_b, dtype=bool)
        self.phi_cap = np.full(n_b, np.inf)
        self.phi_inf = np.full(n_b, np.inf)
        self.phi_peri = np.full(n_b, np.inf)

        n_sub = int(np.ceil(self.dphi / max_step))
        h = self.dphi / n_sub
        phi_now = 0.0

        def f(uu):
            return 3.0 * uu * uu - uu

        for j in range(1, n_phi):
            for _ in range(n_sub):
                u_prev, w_prev = u, w
                # RK4 on (u, w) with u' = w, w' = 3u^2 - u
                k1u, k1w = w, f(u)
                k2u, k2w = w + 0.5 * h * k1w, f(u + 0.5 * h * k1u)
                k3u, k3w = w + 0.5 * h * k2w, f(u + 0.5 * h * k2u)
                k4u, k4w = w + h * k3w, f(u + h * k3u)
                u = u + h / 6.0 * (k1u + 2 * k2u + 2 * k3u + k4u)
                w = w + h / 6.0 * (k1w + 2 * k2w + 2 * k3w + k4w)
                phi_now += h

                peri = alive & (w_prev > 0) & (w <= 0)
                if peri.any():
                    frac = w_prev[peri] / (w_prev[peri] - w[peri])
                    self.phi_peri[peri] = phi_now - h + h * frac
                cap = alive & (u >= U_HORIZON)
                if cap.any():
                    frac = (U_HORIZON - u_prev[cap]) / (u[cap] - u_prev[cap])
                    self.phi_cap[cap] = phi_now - h + h * frac
                    captured |= cap
                esc = alive & (u <= 0.0)
                if esc.any():
                    frac = u_prev[esc] / (u_prev[esc] - u[esc])
                    self.phi_inf[esc] = phi_now - h + h * frac
                dead = cap | esc
                if dead.any():
                    alive &= ~dead
                    # Park finished rays at the fixed point u = w = 0 so they cannot blow up.
                    u = np.where(alive, u, 0.0)
                    w = np.where(alive, w, 0.0)

            # Clean table: captured rays read as the horizon, escaped rays as infinity.
            # Both are rejected later by the radius checks, and the values stay continuous.
            table[:, j] = np.where(captured, U_HORIZON, np.where(alive, u, 0.0))

        # Rays still circling at phi_max sit on the photon ring: call them captured.
        still = alive
        self.phi_cap[still] = self.phi_max
        self.escaped = np.isfinite(self.phi_inf)
        self.phi_end = np.minimum(self.phi_cap, self.phi_inf)
        self.u = table
        # Inverse of phi_inf(b) for escaping rays: which b ends up pointing at a given
        # sky angle. phi_inf falls monotonically with b, so sort once and interpolate.
        order = np.argsort(self.phi_inf[self.escaped])
        self.inf_phi_sorted = self.phi_inf[self.escaped][order]
        self.inf_b_sorted = self.b[self.escaped][order]

    def b_for_sky(self, phi_s):
        """Impact parameter whose ray escapes at in-plane angle phi_s. NaN if none."""
        p = self.inf_phi_sorted
        out = np.interp(phi_s, p, self.inf_b_sorted)
        return np.where((phi_s >= p[0]) & (phi_s <= p[-1]), out, np.nan)

    # ------------------------------------------------------------------ lookups
    def b_index(self, b):
        x = np.clip((np.asarray(b) - self.b0) / self.db, 0.0, len(self.b) - 1.000001)
        i = x.astype(np.int64)
        return i, x - i

    def u_at(self, b, phi):
        """Bilinear u(b, phi). Shapes of b and phi broadcast together."""
        i, fb = self.b_index(b)
        y = np.clip(np.asarray(phi) / self.dphi, 0.0, len(self.phi) - 1.000001)
        j = y.astype(np.int64)
        fp = y - j
        t = self.u
        top = t[i, j] * (1 - fp) + t[i, j + 1] * fp
        bot = t[i + 1, j] * (1 - fp) + t[i + 1, j + 1] * fp
        return top * (1 - fb) + bot * fb

    def per_b(self, arr, b):
        """Linear interpolation of a per-b array (phi_end and friends)."""
        i, fb = self.b_index(b)
        a0, a1 = arr[i], arr[i + 1]
        both = np.isfinite(a0) & np.isfinite(a1)
        out = np.where(both, a0 * (1 - fb) + a1 * fb, np.where(fb < 0.5, a0, a1))
        return out

    def nearest_escaped(self, b):
        i, fb = self.b_index(b)
        return self.escaped[np.where(fb < 0.5, i, i + 1)]

    # ------------------------------------------------------- inverse (point) lens
    def solve_b(self, phi_q, u_q):
        """For each target (phi_q, u_q), the largest b whose ray passes through it.

        Largest b means least bent: that is the primary image along this side.
        Returns NaN where no ray reaches the point (it hides behind the shadow).
        """
        phi_q = np.atleast_1d(phi_q)
        u_q = np.atleast_1d(u_q)
        y = np.clip(phi_q / self.dphi, 0.0, len(self.phi) - 1.000001)
        j = y.astype(np.int64)
        fp = (y - j)[:, None]
        cols = self.u[:, j].T * (1 - fp) + self.u[:, j + 1].T * fp   # (n_pts, n_b)
        ok = (cols > 1e-9) & (cols < U_HORIZON - 1e-6)
        ok &= (phi_q[:, None] < self.phi_end[None, :])
        f = cols - u_q[:, None]
        cross = ok[:, :-1] & ok[:, 1:] & (np.sign(f[:, :-1]) != np.sign(f[:, 1:]))
        out = np.full(len(phi_q), np.nan)
        has = cross.any(axis=1)
        if has.any():
            rows = np.nonzero(has)[0]
            # last True along each row = largest b
            last = cross.shape[1] - 1 - np.argmax(cross[rows, ::-1], axis=1)
            f0 = f[rows, last]
            f1 = f[rows, last + 1]
            frac = f0 / (f0 - f1)
            out[rows] = self.b[last] + frac * self.db
        return out
