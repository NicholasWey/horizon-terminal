"""Turns the scene into characters and colors.

Per screen cell, once (View): the camera ray, its impact parameter b, its plane
(e1, e2), and where it crosses the disk plane: up to three times, giving the
direct disk image, the lensed image arching over the top, and the photon ring.

Per frame (Renderer): look up gas at those crossings, Doppler-boost it, find the
planet along each ray, add stars, then lay ships and effects on top by running
the lens backwards from each object to the cells that see it.
"""

import math
import threading

import numpy as np

from fluid import EMIS
from lens import U_HORIZON
from world import N_PSI, R_GRID_MAX, R_ISCO, r_index, terrain

RAMP = np.array(list(" .:-=+*#%@"))
# Ship sprites by heading octant (0 = right, counting counterclockwise), as
# (col offset, row offset, glyph, part). Truss-and-module ships: the truss glows
# while the engine burns. Only glyphs present in Cascadia / CaskaydiaCove.
SHIP_SPRITES = {
    0: [(-1, 0, "═", "truss"), (0, 0, "■", "hull"), (1, 0, "▶", "nose")],
    1: [(0, 0, "▪", "hull"), (1, 0, "◥", "nose")],
    2: [(0, 0, "║", "truss"), (0, -1, "▲", "nose")],
    3: [(0, 0, "▪", "hull"), (-1, 0, "◤", "nose")],
    4: [(1, 0, "═", "truss"), (0, 0, "■", "hull"), (-1, 0, "◀", "nose")],
    5: [(0, 0, "▪", "hull"), (-1, 0, "◣", "nose")],
    6: [(0, 0, "║", "truss"), (0, 1, "▼", "nose")],
    7: [(0, 0, "▪", "hull"), (1, 0, "◢", "nose")],
}
# Far-side ships are ~40% farther from the camera: a smaller sprite reads as distance.
SHIP_FAR = "▸◥▴◤◂◣▾◢"
ASPECT = 2.1               # terminal cell height / width

# Braille: dot (sub_col, sub_row) -> bit. U+2800 + bits is the glyph.
_BRAILLE_BITS = np.array([[0x01, 0x08],
                          [0x02, 0x10],
                          [0x04, 0x20],
                          [0x40, 0x80]])             # [sub_row, sub_col]
# Ordered-dither thresholds over the 2 x 4 dots: a smooth brightness ramp lights
# dots in a scattered order instead of filling rows, so gradients stay even.
_DITHER = (np.array([[0, 4],
                     [6, 2],
                     [1, 5],
                     [7, 3]]) + 0.5) / 8.0
BRAILLE = np.array([chr(0x2800 + i) for i in range(256)])
_DITHER_FLAT = _DITHER.reshape(-1).astype(np.float32)   # in (sub_row, sub_col) order
_BITS_FLAT = _BRAILLE_BITS.reshape(-1)

# Blackbody-ish ramp for the disk, keyed by observed temperature.
_T_KEYS = np.array([0.0, 0.25, 0.45, 0.65, 0.82, 0.95, 1.15])
_T_RGB = np.array([
    [70, 12, 10],
    [165, 40, 18],
    [235, 95, 35],
    [255, 160, 70],
    [255, 215, 150],
    [255, 245, 225],
    [205, 225, 255],
], dtype=float)

# The orb's palette (planet_rgb). The planet itself now uses the Earth-like colors below.
_PLANET = np.array([
    [26, 29, 46],      # dark
    [118, 53, 82],     # shadow (orb shadow * 0.6)
    [61, 184, 176],    # mid
    [180, 104, 200],   # bright
    [232, 234, 248],   # specular
], dtype=float)
_PLANET_KEYS = np.array([0.0, 0.18, 0.45, 0.75, 1.0])


def _load_orb_palette():
    """Same source as orb.py: the Caelestia-generated kitty colors, when present."""
    import os
    try:
        conf = {}
        with open(os.path.expanduser("~/.local/share/kitty-dynamic-colors.conf")) as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2 and not line.startswith("#"):
                    conf[parts[0]] = parts[1].lstrip("#")
        hexes = [conf[k] for k in ("color0", "color1", "color2", "color6", "color7")]
        pal = np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in hexes], dtype=float)
        pal[1] *= 0.6          # orb.py dims the shadow accent the same way
        return pal
    except (OSError, KeyError, ValueError):
        return None


_p = _load_orb_palette()
if _p is not None:
    _PLANET = _p


def temp_rgb(t):
    t = np.clip(t, 0.0, 1.15)
    return np.stack([np.interp(t, _T_KEYS, _T_RGB[:, c]) for c in range(3)], axis=-1)


def planet_rgb(v):
    v = np.clip(v, 0.0, 1.0)
    return np.stack([np.interp(v, _PLANET_KEYS, _PLANET[:, c]) for c in range(3)], axis=-1)


# An Earth-like planet: oceans, lowland green, highland brown, ice, a blue limb.
_DEEP = np.array([16.0, 44.0, 120.0])          # open ocean
_COAST = np.array([30.0, 82.0, 170.0])         # water near land: still plainly water
_LOWLAND = np.array([96.0, 168.0, 72.0])
_HIGHLAND = np.array([184.0, 156.0, 98.0])
_ICE = np.array([225.0, 234.0, 245.0])
_NIGHT = np.array([22.0, 24.0, 36.0])          # unlit ground, just above black space
_AIR = np.array([70.0, 125.0, 240.0])
_TOWN = np.array([185.0, 130.0, 72.0])
_CITY = np.array([232.0, 182.0, 108.0])


def _mix(a, b, f):
    return a + (b - a) * f[:, None]


def rot_y(v, a):
    """Rotate vectors (..., 3) about +y by angle a (right-handed: z toward x)."""
    c, s = math.cos(a), math.sin(a)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    return np.stack([x * c + z * s, y, -x * s + z * c], axis=-1)


class View:
    """Static ray geometry for one terminal size, tilt and zoom."""

    def __init__(self, lens, cols, rows, incl_deg=9.0, zoom=1.0):
        self.lens = lens
        self.cols, self.rows = cols, rows
        self.zoom = zoom
        r0 = lens.r_cam
        inc = math.radians(incl_deg)
        self.C = r0 * np.array([0.0, math.sin(inc), math.cos(inc)])
        self.e1 = self.C / r0
        self.f = -self.e1
        self.right = np.array([1.0, 0.0, 0.0])
        self.up = np.array([0.0, math.cos(inc), -math.sin(inc)])

        half_w = 27.0 / zoom
        half_h = 11.5 / zoom
        self.s = max(half_w / (cols / 2), half_h / (rows / 2 * ASPECT)) / r0
        xs = (np.arange(cols) + 0.5 - cols / 2) * self.s
        ys = -(np.arange(rows) + 0.5 - rows / 2) * self.s * ASPECT
        rays = self._rays(xs, ys)
        self.d, self.b, self.e2, self.n = rays["d"], rays["b"], rays["e2"], rays["n"]
        self.phi_end, self.phi_peri = rays["phi_end"], rays["phi_peri"]
        self.escaped = rays["escaped"]
        self.cross = rays["cross"]
        self.N = len(self.d)
        self._sub = None
        self._warming = False

    def warm(self):
        """Build the braille geometry on a background thread (numpy releases the GIL
        for the heavy array work), so the frame loop never waits for it."""
        if self._sub is None and not self._warming:
            self._warming = True
            threading.Thread(target=lambda: self.sub, daemon=True).start()

    @property
    def sub_ready(self):
        return self._sub is not None

    @property
    def sub(self):
        """The disk crossings sampled 2 x 4 per cell (one ray per braille dot), built
        on first use. Rays are stored cell by cell, (row, col, sub_row, sub_col), so
        reshape(-1, 8) gives each cell its dots with no copying. Each crossing keeps
        only the rays that hit the disk, with everything static precomputed. Every
        dot also keeps its ray plane normal n and impact parameter b, which is all
        it takes to find the planet along it each frame."""
        if self._sub is None:
            cols, rows = self.cols, self.rows
            xs = (np.arange(cols * 2) + 0.5 - cols) * self.s / 2
            ys = -(np.arange(rows * 4) + 0.5 - rows * 2) * self.s * ASPECT / 4
            rays = self._rays(xs, ys, full=False)
            # Grid order is (row, sub_row, col, sub_col); regroup by cell.
            perm = (np.arange(rows * 4 * cols * 2).reshape(rows, 4, cols, 2)
                    .transpose(0, 2, 1, 3).reshape(-1))
            cross = []
            for c in rays["cross"]:
                ok = c["ok"][perm]
                idx = np.nonzero(ok)[0]
                src = perm[idx]
                g = c["g"][src].astype(np.float32)
                cross.append({
                    "idx": idx,
                    "flat0": (c["ir"][src] * N_PSI).astype(np.int64),
                    "jf": (c["psi"][src] / (2 * np.pi) * N_PSI).astype(np.float32),
                    "g": g, "g3": g ** 3,
                    "phi": c["phi"][src].astype(np.float32),
                })
            e2 = rays["e2"][perm]
            n = np.cross(np.broadcast_to(self.e1, e2.shape), e2)
            self._sub = {"M": len(perm), "cross": cross,
                         "n": n.astype(np.float32), "b": rays["b"][perm]}
        return self._sub

    def _rays(self, xs, ys, full=True):
        """Per-ray geometry for a grid of screen offsets: direction, impact parameter,
        ray plane, and up to three disk-plane crossings. full=False skips what only
        the planet and stars need (the braille rays are just for the disk)."""
        lens = self.lens
        r0 = lens.r_cam
        X, Y = np.meshgrid(xs, ys)
        d = self.f[None, :] + X.reshape(-1, 1) * self.right + Y.reshape(-1, 1) * self.up
        d /= np.linalg.norm(d, axis=1, keepdims=True)

        cd = d @ self.e1
        perp = d - cd[:, None] * self.e1
        sin_a = np.linalg.norm(perp, axis=1)
        b = r0 * sin_a
        e2 = perp / np.maximum(sin_a, 1e-12)[:, None]
        phi_end = lens.per_b(lens.phi_end, b)
        if full:
            n = np.cross(np.broadcast_to(self.e1, e2.shape), e2)
            phi_peri = lens.per_b(lens.phi_peri, b)
            escaped = lens.nearest_escaped(b)
        else:
            n = phi_peri = escaped = None

        # Photon angular momentum about +y; the photon travels along -d toward the
        # camera. The camera sits at x = 0, so -(C x d)_y = -C_z d_x.
        Ly = -self.C[2] * d[:, 0]
        # Likewise e1 has no x part, so crossing positions need only these.
        e1z = self.e1[2]
        e2x, e2z = e2[:, 0], e2[:, 2]

        # Disk-plane crossings: e1y cos(phi) + e2y sin(phi) = 0
        delta = np.arctan2(e2[:, 1], self.e1[1])
        phi0 = (delta + math.pi / 2) % math.pi
        phi0 = np.where(phi0 < 1e-4, phi0 + math.pi, phi0)
        cross = []
        for k in range(3):
            phk = phi0 + k * math.pi
            ok = phk < np.minimum(phi_end - 1e-3, lens.phi_max)
            u = lens.u_at(b, phk)
            ok &= (u > 1.0 / R_GRID_MAX) & (u < 1.0 / 2.06)
            r = 1.0 / np.maximum(u, 1e-9)
            c, sn = np.cos(phk), np.sin(phk)
            psi = np.arctan2(sn * e2x, c * e1z + sn * e2z)      # r > 0 cancels in atan2
            # Doppler factor for gas on circular orbits (coordinate angular speed r^-1.5).
            rr = np.maximum(r, 3.01)
            om = rr ** -1.5
            g_circ = np.sqrt(np.clip(1.0 - 3.0 / rr, 1e-3, 1.0)) / (1.0 - om * Ly)
            # Inside the ISCO gas plunges; use plain gravitational redshift.
            g_plunge = np.sqrt(np.clip(1.0 - 2.0 / r, 1e-3, 1.0))
            g = np.where(r >= R_ISCO, g_circ, g_plunge)
            ir = np.clip(r_index(r).astype(np.int64), 0, None)
            ok &= ir < len(_radii_cache())
            ir = np.where(ok, ir, 0)
            cross.append({
                "ok": ok, "r": r, "psi": psi, "g": np.clip(g, 0.05, 3.0), "ir": ir,
                "phi": phk,
            })
        return {"d": d, "b": b, "e2": e2, "n": n, "phi_end": phi_end,
                "phi_peri": phi_peri, "escaped": escaped, "cross": cross}

    # ------------------------------------------------------------ projections
    def cell_of_dir(self, d):
        """Screen cell (col, row floats) for camera-frame directions d (M, 3)."""
        df = d @ self.f
        col = (d @ self.right) / np.maximum(df, 1e-9) / self.s + self.cols / 2 - 0.5
        row = -(d @ self.up) / np.maximum(df, 1e-9) / (self.s * ASPECT) + self.rows / 2 - 0.5
        return col, row, df > 0

    def straight(self, P):
        """Unlensed projection of camera-frame points (M, 3)."""
        d = P - self.C
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return self.cell_of_dir(d)

    def lensed(self, P, secondary=True):
        """Lensed images of camera-frame points (M, 3): primary and secondary.
        Returns (col, row, visible, phi) per image (just the primary if secondary=False).
        phi is how far round the hole the ray travels to reach the point: it orders the
        point against disk crossings and the planet along the same ray."""
        lens = self.lens
        r0 = lens.r_cam
        q = np.linalg.norm(P, axis=1)
        qe1 = P @ self.e1
        perp = P - qe1[:, None] * self.e1
        pn = np.linalg.norm(perp, axis=1)
        e2 = perp / np.maximum(pn, 1e-12)[:, None]
        phi_q = np.arctan2(pn, qe1)
        out = []
        sides = ((phi_q, 1.0), (2 * math.pi - phi_q, -1.0)) if secondary else ((phi_q, 1.0),)
        for phi, sgn in sides:
            b = lens.solve_b(phi, 1.0 / q)
            vis = np.isfinite(b)
            sb = np.where(vis, b, 0.0) / r0
            d = -np.sqrt(1 - sb**2)[:, None] * self.e1 + (sgn * sb)[:, None] * e2
            col, row, front = self.cell_of_dir(d)
            out.append((col, row, vis & front, phi))
        return out

    def plane_point(self, col, row):
        """Disk-plane point (camera frame) seen through a screen cell.

        Follows the cell's own bent ray to where it first crosses the plane, so an
        object placed there appears in exactly that cell. Falls back to a straight
        ray for cells whose light never reaches the plane (sky, shadow)."""
        i = int(np.clip(row, 0, self.rows - 1)) * self.cols + int(np.clip(col, 0, self.cols - 1))
        c0 = self.cross[0]
        if c0["ok"][i]:
            r = min(c0["r"][i], 45.0)
            psi = c0["psi"][i]
            return np.array([r * math.sin(psi), 0.0, r * math.cos(psi)])
        d = self.d[i]
        if d[1] >= -1e-6:
            d = d.copy()
            d[1] = -1e-6
        t = -self.C[1] / d[1]
        P = self.C + t * d
        r = math.hypot(P[0], P[2])
        if r > 45.0:
            P = P * 45.0 / r
        return P


_RADII = None


def _radii_cache():
    global _RADII
    if _RADII is None:
        from world import grid_radii
        _RADII = grid_radii()
    return _RADII


# Points on a unit sphere (axes and cube corners) plus the centre: enough to bound
# the impact parameters of the planet's secondary image.
_SPHERE_PTS = np.vstack([np.zeros(3), np.eye(3), -np.eye(3),
                         np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1)
                                   for z in (-1, 1)]) / math.sqrt(3)])


def _planet_rays(lens, e1, e2, b, phi_end, phi_peri, P, planet, t, th):
    """March rays (e2, b) to the planet: for each, the point of closest approach to the
    planet centre on the ray's orbit near phi_p (and one lap later), then a sphere hit
    test there. Returns (hit mask, phi, L, rgb, kind) with the last four for hits only.
    kind: 0 water, 1 land (and ice), 2 a lit town on the night side."""
    R = planet.radius
    m = len(b)
    hit_phi = np.full(m, np.inf)
    hit_L = np.zeros(m)
    hit_rgb = np.zeros((m, 3))
    hit_kind = np.zeros(m, dtype=np.int8)
    pe2, pe1 = e2 @ P, P @ e1
    phi_p = np.arctan2(pe2, pe1) % (2 * np.pi)
    q2 = pe1 * pe1 + pe2 * pe2                   # planet centre's in-plane distance^2
    pn2 = np.maximum(P @ P - q2, 0.0)            # and its offset from the plane, squared
    q = np.sqrt(q2)
    done = np.zeros(m, dtype=bool)
    Ldir = -P / np.linalg.norm(P)
    spin = planet.spin(t)
    grid = np.zeros((planet.LAT_BINS, planet.LON_BINS), dtype=bool)   # landed ships' bins
    for la, lo in planet.lights:
        grid[la, lo] = True
    for extra in (0.0, 2 * np.pi):
        ph = phi_p + extra
        ok = (~done) & (ph < phi_end)
        u = lens.u_at(b, ph)
        ok &= (u > 1e-6) & (u < U_HORIZON)
        if not ok.any():
            continue
        # Miss distance from the planet centre to the ray's tangent line at phi_p, in
        # scalars: with P - Rp = (q - r) r_hat + (n.P) n and T = alpha r_hat + beta
        # p_hat, d^2 = (q - r)^2 beta^2 + (n.P)^2, beta^2 = u^2 / (u'^2 + u^2).
        # Cheap enough for every candidate, so the vector work below runs only on
        # actual hits. (On the camera-hole axis every ray plane contains the planet
        # centre, so the plane test alone passes ~20x more rays than hit.)
        r = 1.0 / np.maximum(u, 1e-9)
        up2 = np.maximum(1.0 / b**2 - u**2 + 2 * u**3, 0.0)
        d2 = (q - r) ** 2 * (u * u / np.maximum(up2 + u * u, 1e-30)) + pn2
        hit = ok & (d2 < R * R)
        if not hit.any():
            continue
        hidx = np.nonzero(hit)[0]
        e2h, uh, rh, phh = e2[hidx], u[hidx], r[hidx], ph[hidx]
        cph, sph = np.cos(phh)[:, None], np.sin(phh)[:, None]
        rhat = cph * e1 + sph * e2h
        phat = -sph * e1 + cph * e2h
        up = np.sqrt(up2[hidx])
        up = np.where(phh < phi_peri[hidx], up, -up)
        T = -up[:, None] * rhat + uh[:, None] * phat
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        Rp = rh[:, None] * rhat
        D = P - Rp
        O = Rp + np.sum(D * T, axis=1)[:, None] * T - P
        d2 = d2[hit]
        depth = np.sqrt(np.maximum(R * R - d2, 0.0))
        Nrm = (O - depth[:, None] * T) / R
        lam = Nrm @ Ldir
        # Rim: seen edge-on, the atmosphere glows blue and catches scattered disk light,
        # so the night side still reads as a sphere against black space.
        facing = np.abs(np.sum(Nrm * T, axis=1))
        rim = (1.0 - facing) ** 2
        day = np.clip((lam + 0.06) / 1.06, 0.0, 1.0) ** 0.8      # a little twilight
        v = np.clip(0.2 + 0.8 * day + 0.22 * rim, 0, 1)
        Lp = 0.22 + 0.7 * v
        # Surface, in the planet's own (spinning) frame.
        nb = rot_y(rot_y(Nrm, th), -spin)        # camera frame -> world -> planet body
        hgt = terrain(nb)
        lat = np.arcsin(np.clip(nb[:, 1], -1, 1))
        lon = np.arctan2(nb[:, 0], nb[:, 2])
        land = hgt > 0
        ice = np.abs(lat) > 1.12 + 0.08 * np.sin(3 * lon)
        base = np.where(land[:, None],
                        _mix(_LOWLAND, _HIGHLAND, np.clip((hgt - 0.5) / 1.3, 0, 1)),
                        _mix(_COAST, _DEEP, np.clip(-hgt / 0.4, 0, 1)))
        base[ice] = _ICE
        col = (base * day[:, None] + _NIGHT * (1 - day)[:, None]
               + _AIR * (rim * (0.25 + 0.75 * day))[:, None])
        # Night side: native towns on the lowlands, and brighter cities where ships
        # have landed (planet.lights, kept between runs).
        night = lam < 0.02
        fy = (lat / np.pi + 0.5) * planet.LAT_BINS
        fx = (lon / (2 * np.pi)) % 1.0 * planet.LON_BINS
        lb = fy.astype(np.int64) % planet.LAT_BINS
        ob = fx.astype(np.int64) % planet.LON_BINS
        # Towns sit on a grid 3x finer than the light bins; a hash decides which are
        # inhabited, so lights come as scattered specks, not solid blocks.
        ty, tx = (fy * 3).astype(np.int64), (fx * 3).astype(np.int64)
        speck = ((ty * 7919) ^ (tx * 104729)) % 101
        native = land & ~ice & (hgt < 0.9) & (speck < 5)
        settled = grid[lb, ob] & (speck < 35)
        town = night & (native | settled)
        if town.any():
            twinkle = 0.85 + 0.15 * np.sin(t * 0.05 + lb * 1.7 + ob)
            col[night & native] = _TOWN
            Lp[night & native] = 0.55
            col[night & settled] = _CITY
            Lp[night & settled] = (0.75 * twinkle)[night & settled]
        hit_kind[hidx] = np.where(town, 2, (land | ice).astype(np.int8))
        hit_phi[hidx] = ph[hidx]
        hit_L[hidx] = Lp
        hit_rgb[hidx] = np.clip(col, 0, 255)
        done[hidx] = True
    return done, hit_phi[done], hit_L[done], hit_rgb[done], hit_kind[done]


class Renderer:
    def __init__(self, seed=7, n_stars=9000):
        rng = np.random.default_rng(seed)
        # Star catalog: uniform directions on the sky, mostly faint.
        v = rng.normal(size=(n_stars, 3))
        self.star_dir = v / np.linalg.norm(v, axis=1, keepdims=True)
        self.star_mag = rng.random(n_stars) ** 2.5
        self.exposure = 1.6
        self.rng = rng
        self.mode = "braille"          # gas drawn as braille dots, or "ascii" (ramp glyphs)
        # Wait for the braille geometry if it isn't built yet. The live app says no:
        # it draws ASCII gas for the frame or two the background build takes.
        self.block_on_sub = True

    # ---------------------------------------------------------------- frame
    def render(self, view, scene, ui=None):
        rows, cols = view.rows, view.cols
        N = view.N
        th = scene.theta_cam
        t = scene.t
        L = np.zeros(N)
        rgb = np.zeros((N, 3))
        trans = np.ones(N)

        fluid = scene.fluid
        self.occ = []                     # per crossing: (phi, alpha), for overlay depth tests

        # Planet along each ray (camera frame)
        planet = scene.planet
        px, pz = planet.pos(t)
        Pw = np.array([px, 0.0, pz])
        P = rot_y(Pw, -th)
        hit_phi, hit_L, hit_rgb = self._planet(view, P, planet, t, th)
        self.hit_phi = hit_phi
        self.planet_depth = float(np.linalg.norm(P - view.C))
        planet_done = np.zeros(N, dtype=bool)

        for k, c in enumerate(view.cross):
            # Planet in front of this crossing?
            front = (~planet_done) & (hit_phi < c["phi"])
            if front.any():
                self._add(L, rgb, trans, front, hit_L, hit_rgb)
                trans[front] = 0.0
                planet_done |= front

            ok = c["ok"] & (trans > 0.01)
            if not ok.any():
                continue
            idx = np.nonzero(ok)[0]
            E, T_obs, alpha = self._gas(c, idx, fluid, th)
            a_full = np.zeros(N)
            a_full[idx] = alpha
            self.occ.append((c["phi"], a_full))
            tr = trans[idx]
            col = temp_rgb(T_obs)
            L[idx] += tr * E
            rgb[idx] += (tr * E)[:, None] * col
            trans[idx] = tr * (1.0 - alpha)

        rest = (~planet_done) & np.isfinite(hit_phi)
        if rest.any():
            self._add(L, rgb, trans, rest, hit_L, hit_rgb)
            trans[rest] = 0.0

        B = 1.0 - np.exp(-L * self.exposure)
        gi = np.clip((B * (len(RAMP) - 1) + 0.35).astype(np.int64), 0, len(RAMP) - 1)
        chars = RAMP[gi].copy()
        color = rgb / np.maximum(L, 1e-9)[:, None]
        color *= (0.45 + 0.55 * B)[:, None]
        color = np.clip(color, 0, 255)
        # Fine (braille) frame: gas, planet and overlays all go to 2 x 4 dots per cell.
        self.fine = self.mode == "braille" and (self.block_on_sub or view.sub_ready)
        self.pdot = None
        if self.fine:
            pl = self._planet_dots(view, P, planet, t, th, np.isfinite(hit_phi))
            self._braille(view, scene, chars, color, pl)
        self._stars(view, th, chars, color, B, trans)

        chars = chars.reshape(rows, cols)
        color = color.reshape(rows, cols, 3)
        self._overlays(view, scene, chars, color, ui)
        return chars, color

    def _stars(self, view, th, chars, color, B, trans):
        """Lens each star forward onto the screen: find the b whose escaping ray points
        at it (primary image), and the b going round the other side (secondary)."""
        lens = view.lens
        # A cell covers 1/zoom^2 times more sky zoomed out, so it would collect that
        # many more stars. Use only zoom^1.5 of the catalog: a little richer per cell
        # than at zoom 1 (a wide view should feel like more sky), never cluttered. The
        # catalog is in random order, so the mix of faint and bright stays the same.
        k = len(self.star_dir) if view.zoom >= 1.0 else max(int(len(self.star_dir) * view.zoom ** 1.5), 1)
        S = rot_y(self.star_dir[:k], -th)
        se1 = S @ view.e1
        perp = S - se1[:, None] * view.e1
        pn = np.linalg.norm(perp, axis=1)
        e2 = perp / np.maximum(pn, 1e-12)[:, None]
        phi_s = np.arctan2(pn, se1)
        r0 = lens.r_cam
        for phi, sgn, dim in ((phi_s, 1.0, 1.0), (2 * np.pi - phi_s, -1.0, 0.45)):
            b = lens.b_for_sky(phi)
            ok = np.isfinite(b)
            if not ok.any():
                continue
            sb = b[ok] / r0
            d = -np.sqrt(1 - sb**2)[:, None] * view.e1 + (sgn * sb)[:, None] * e2[ok]
            col, row, front = view.cell_of_dir(d)
            ci = np.round(col).astype(np.int64)
            ri = np.round(row).astype(np.int64)
            on = front & (ci >= 0) & (ci < view.cols) & (ri >= 0) & (ri < view.rows)
            idx = ri[on] * view.cols + ci[on]
            mag = self.star_mag[:k][ok][on] * dim
            keep = (B[idx] < 0.1) & (trans[idx] > 0.3) & view.escaped[idx] & (mag > 0.04)
            keep &= (chars[idx] == " ") | (chars[idx] == ".")      # never over gas dots
            idx, mag = idx[keep], mag[keep]
            g = np.where(mag > 0.75, "+", np.where(mag > 0.35, "∙", "·"))
            chars[idx] = g
            color[idx] = (np.array([175.0, 190.0, 240.0]) * (0.35 + 0.65 * mag)[:, None]
                          * trans[idx][:, None])

    @staticmethod
    def _gas(c, idx, fluid, th):
        """Sample the fluid where rays idx cross the disk (crossing c). Returns
        observed emission, observed temperature and opacity."""
        ir = c["ir"][idx]
        psi_w = c["psi"][idx] + th
        j = ((psi_w / (2 * np.pi)) % 1.0 * N_PSI).astype(np.int64) % N_PSI
        rho = fluid.rho[ir, j].astype(float)
        temp = fluid.T[ir, j].astype(float)
        g = c["g"][idx]
        # Emission ~ rho T^4 (a thin disk radiates like a blackbody at T).
        # Beaming: g^3 (specific intensity) rather than g^4 (bolometric), so the
        # receding side stays readable in a handful of glyph levels.
        em = EMIS * rho * temp**4
        E = em * g**3
        T_obs = temp * g
        alpha = 1.0 - np.exp(-(2.4 * em + 0.06 * rho))
        return E, T_obs, alpha

    def _braille(self, view, scene, chars, color, planet):
        """Redraw gas and planet at 2 x 4 dots per cell. Each dot is its own ray.

        Gas dots light by ordered dithering of their own brightness. Planet dots
        light where the sphere covers them (so the limb is round to a dot), dense on
        the day side, sparse on the night side, and solid where a town glows. Gas
        crossings behind the planet along a dot's ray are dropped; gas in front dims
        it. A cell is colored by the light-weighted mix of what its dots show."""
        sub = view.sub
        M = sub["M"]
        L = np.zeros(M, np.float32)
        LT = np.zeros(M, np.float32)               # emission-weighted observed temperature
        trans = np.ones(M, np.float32)
        rho_f = scene.fluid.rho.reshape(-1)
        T_f = scene.fluid.T.reshape(-1)
        shift = scene.theta_cam / (2 * np.pi) * N_PSI
        pidx, pphi, pL, prgb, pkind = planet
        ptown = pkind == 2
        pdot = None                       # each dot's planet phi, if the planet is on screen
        if len(pidx) > 0:
            pdot = np.full(M, np.inf, np.float32)
            pdot[pidx] = pphi
            self.pdot = pdot
        for c in sub["cross"]:
            idx = c["idx"]
            flat = c["flat0"] + (c["jf"] + np.float32(shift)).astype(np.int64) % N_PSI
            rho = rho_f.take(flat)
            temp = T_f.take(flat)
            t2 = temp * temp
            em = np.float32(EMIS) * rho * t2 * t2
            if pdot is not None:
                em = em * (c["phi"] < pdot.take(idx))      # behind the planet: unseen
            tr = trans[idx]
            E = tr * em * c["g3"]
            L[idx] += E
            LT[idx] += E * temp * c["g"]
            trans[idx] = tr * np.exp(-(np.float32(2.4) * em + np.float32(0.06) * rho))

        L8 = L.reshape(-1, 8)                                  # (cells, dots)
        B8 = 1.0 - np.exp(-L8 * np.float32(self.exposure))
        # Brightness maps to dots one to one: B = k/8 lights k dots, the same scale on
        # which the ASCII ramp shows its first '.' at B ~ 0.07.
        lit = B8 > _DITHER_FLAT
        Lc = L8.sum(axis=1)
        Tc = LT.reshape(-1, 8).sum(axis=1) / np.maximum(Lc, 1e-9)
        bright = B8.max(axis=1)
        rgb = temp_rgb(Tc) * (0.35 + 0.65 * bright)[:, None] * Lc[:, None]
        wsum = Lc.astype(float)

        if pdot is not None:
            tp = trans[pidx].astype(float)                     # gas between camera and planet
            # The planet is solid: every covered dot is on, and shading lives in the
            # color. Only gas in front thins it out.
            dens = np.minimum(tp / 0.6, 1.0)
            cell, d = pidx // 8, pidx % 8
            on = dens > _DITHER_FLAT[d]
            # A cell holding a town shows just the town: its dots, its warm color.
            town_cell = np.zeros(len(lit), dtype=bool)
            town_cell[cell[ptown & on]] = True
            quiet = town_cell[cell] & ~ptown
            on &= ~quiet
            lit.reshape(-1)[pidx[on]] = True
            # Sharp coasts: a cell can only have one color, so a cell that is part land
            # and part water takes the color of whichever covers more of its dots
            # instead of a murky average of the two.
            nland = np.zeros(len(lit))
            nwater = np.zeros(len(lit))
            np.add.at(nland, cell, (on & (pkind == 1)).astype(float))
            np.add.at(nwater, cell, (on & (pkind == 0)).astype(float))
            land_wins = nland[cell] >= nwater[cell]
            minority = ((pkind == 1) & ~land_wins) | ((pkind == 0) & land_wins)
            w = tp * pL * ~quiet * ~minority
            np.add.at(rgb, cell, w[:, None] * prgb)
            np.add.at(wsum, cell, w)

        bits = lit @ _BITS_FLAT
        show = bits > 0
        gi = np.nonzero(show)[0]
        chars[gi] = BRAILLE[bits[gi]]
        color[gi] = np.clip(rgb[gi] / np.maximum(wsum[gi], 1e-9)[:, None], 0, 255)
        # Glyphs from the cell pass (ramp gas, planet) that have no dots here go dark.
        chars[~show & (chars != " ")] = " "

    @staticmethod
    def _add(L, rgb, trans, mask, hit_L, hit_rgb):
        tr = trans[mask]
        L[mask] += tr * hit_L[mask]
        rgb[mask] += (tr * hit_L[mask])[:, None] * hit_rgb[mask]

    # --------------------------------------------------------------- planet
    def _planet(self, view, P, planet, t, th):
        """Find cell rays that hit the planet. Returns per-cell (phi_hit or inf, L, rgb)."""
        N = view.N
        hit_phi = np.full(N, np.inf)
        hit_L = np.zeros(N)
        hit_rgb = np.zeros((N, 3))
        cand = np.nonzero(np.abs(view.n @ P) < planet.radius)[0]
        if len(cand):
            got, ph, Lp, col, _ = _planet_rays(view.lens, view.e1, view.e2[cand], view.b[cand],
                                            view.phi_end[cand], view.phi_peri[cand],
                                            P, planet, t, th)
            gi = cand[got]
            hit_phi[gi], hit_L[gi], hit_rgb[gi] = ph, Lp, col
        return hit_phi, hit_L, hit_rgb

    @staticmethod
    def _planet_dots(view, P, planet, t, th, cell_hit):
        """The planet traced along the braille dot rays.

        Only dots in or next to a cell where the cell pass found the planet can hit
        it (plus a patch round each lensed image of its centre, in case the planet is
        smaller than a cell). That matters most edge-on: every ray plane contains the
        camera-hole axis, so with the planet on that axis the plane test alone passes
        nearly every dot. Of those, rays whose plane passes within a radius of the
        planet centre are traced. Returns (dot index, phi, L, rgb, kind) for the hits."""
        sub = view.sub
        lens = view.lens
        rows, cols = view.rows, view.cols
        near = cell_hit.reshape(rows, cols).copy()
        for (c, r, ok, _) in view.lensed(P[None, :]):
            if ok[0]:
                ci, ri = int(round(c[0])), int(round(r[0]))
                near[max(ri - 2, 0):ri + 3, max(ci - 3, 0):ci + 4] = True
        grow = near
        for _ in range(2):                              # two cells of margin all round
            g = grow.copy()
            g[1:] |= grow[:-1]
            g[:-1] |= grow[1:]
            g[:, 1:] |= grow[:, :-1]
            g[:, :-1] |= grow[:, 1:]
            grow = g
        cells = np.nonzero(grow.reshape(-1))[0]
        dots = (cells[:, None] * 8 + np.arange(8)).reshape(-1)
        # The secondary image (light that went round the hole) can be a ring thinner
        # than a cell, which the cell pass misses in long arcs. All its rays share
        # nearly one impact parameter: invert the lens for points on the planet's
        # surface, round the far side, and take every dot in that band of b.
        R = planet.radius
        pts = P + R * _SPHERE_PTS
        qn = np.linalg.norm(pts, axis=1)
        qe1 = pts @ view.e1
        pn = np.linalg.norm(pts - qe1[:, None] * view.e1, axis=1)
        b2 = lens.solve_b(2 * np.pi - np.arctan2(pn, qe1), 1.0 / qn)
        b2 = b2[np.isfinite(b2)]
        if len(b2):
            pad = 0.15 * (b2.max() - b2.min()) + 0.02
            band = np.nonzero((sub["b"] > b2.min() - pad) & (sub["b"] < b2.max() + pad))[0]
            dots = np.union1d(dots, band)
        keep = np.abs(sub["n"][dots] @ P.astype(np.float32)) < R
        cand = dots[keep]
        if len(cand) == 0:
            return cand, np.zeros(0), np.zeros(0), np.zeros((0, 3)), np.zeros(0, np.int8)
        n = sub["n"][cand].astype(float)
        b = sub["b"][cand]
        e2 = np.cross(n, view.e1)                 # (e1, e2, n) is right-handed
        got, ph, Lp, col, kind = _planet_rays(lens, view.e1, e2, b, lens.per_b(lens.phi_end, b),
                                        lens.per_b(lens.phi_peri, b), P, planet, t, th)
        return cand[got], ph, Lp, col, kind

    # ------------------------------------------------------------- overlays
    def _overlays(self, view, scene, chars, color, ui):
        """Ships and effects, placed by running the lens backwards from each object.
        On a fine frame they are drawn in braille dots like the gas and planet;
        otherwise as glyph sprites."""
        th = scene.theta_cam
        rows, cols = view.rows, view.cols
        rng = self.rng
        occ = getattr(self, "occ", [])
        hit_phi = getattr(self, "hit_phi", None)
        planet_depth = getattr(self, "planet_depth", 0.0)
        fine = getattr(self, "fine", False)
        dots = _Dots(rows, cols, getattr(self, "pdot", None), planet_depth) if fine else None
        self.drawn = {"ship": set(), "streak": set()}     # cells, for tests and debugging

        def put(c, r, ch, rgb, kind=None):
            ci, ri = int(round(c)), int(round(r))
            if 0 <= ci < cols and 0 <= ri < rows:
                chars[ri, ci] = ch
                color[ri, ci] = rgb
                if kind:
                    self.drawn[kind].add((ci, ri))

        def cam(x, z):
            return rot_y(np.array([[x, 0.0, z]]), -th)

        def seen(c, r, phi, depth, planet=True):
            """How visible an object is through cell (c, r) when it sits phi along that
            cell's ray: 0 if the planet is in front, dimmed by any gas the ray crosses
            first, half-hidden in gas at its own position (it is inside the disk).
            planet=False skips the planet: fine frames test it dot by dot instead."""
            ci, ri = int(round(c)), int(round(r))
            if not (0 <= ci < cols and 0 <= ri < rows):
                return 0.0
            i = ri * cols + ci
            if planet and hit_phi is not None and _behind_planet(hit_phi[i], phi, depth,
                                                                 planet_depth):
                return 0.0
            vis = 1.0
            for phk, ak in occ:
                if phk[i] < phi - 0.05:
                    vis *= 1.0 - ak[i]
                elif abs(phk[i] - phi) <= 0.05:
                    vis *= 1.0 - 0.5 * ak[i]
            return vis

        def line(c0, r0, c1, r1, rgb, drop=0.12):
            """One glyph per step along the major axis, chosen by where the line sits
            inside the cell (top / middle / bottom, or left / middle / right). That
            gives sub-cell resolution instead of a staircase of slashes."""
            dc, dr = c1 - c0, r1 - r0
            shallow = abs(dc) >= abs(dr)
            n = int(abs(dc) if shallow else abs(dr)) + 1
            for i in range(n + 1):
                if rng.random() < drop:
                    continue                      # a little shimmer
                f = i / n
                c, r = c0 + dc * f, r0 + dr * f
                if shallow:
                    frac = r - round(r)
                    g = "▔" if frac < -0.17 else "▁" if frac > 0.17 else "─"
                else:
                    frac = c - round(c)
                    g = "▏" if frac < -0.17 else "▕" if frac > 0.17 else "│"
                put(c, r, g, rgb, "streak")

        def dot_line(c0, r0, c1, r1, rgb, drop=0.12):
            """The same line one dot per step: 2 x 4 finer than glyphs."""
            assert dots is not None                  # only called in braille mode
            X0, Y0 = _Dots.at(c0, r0)
            X1, Y1 = _Dots.at(c1, r1)
            n = int(max(abs(X1 - X0), abs(Y1 - Y0))) + 1
            f = np.arange(n + 1) / n
            f = f[rng.random(len(f)) > drop]
            X, Y = dots.add(X0 + (X1 - X0) * f, Y0 + (Y1 - Y0) * f, rgb, 0.5)
            self.drawn["streak"].update(zip((X // 2).tolist(), (Y // 4).tolist()))

        def streak(x, z, ux, uz, sv, bright):
            """A light-speed streak along x + s*u, s = sv (increasing), brightness
            bright(s) in [0, 1], lensed point by point so it bends round the hole exactly
            like the ship it delivers. Blue where faint, blue-white where bright (the
            head), and the faint parts shimmer more."""
            pts = rot_y(np.stack([x + ux * sv, np.zeros_like(sv), z + uz * sv], axis=1), -th)
            c, r, ok, _ = view.lensed(pts, secondary=False)[0]
            for i in range(len(sv) - 1):
                if not (ok[i] and ok[i + 1]):
                    continue
                if abs(c[i + 1] - c[i]) > cols / 3 or abs(r[i + 1] - r[i]) > rows / 3:
                    continue          # the image jumps across the shadow: don't bridge it
                k = 0.5 * (bright[i] + bright[i + 1])
                if k < 0.04:
                    continue
                rgb = (_STREAK_FAINT + (_STREAK_HOT - _STREAK_FAINT) * k ** 1.5) * (0.25 + 0.75 * k)
                (dot_line if fine else line)(c[i], r[i], c[i + 1], r[i + 1], rgb,
                                             0.05 + 0.3 * (1.0 - k))

        def head_glow(x, z, k):
            """The bright point at the streak's head."""
            Pe = cam(x, z)
            c1, r1, v1, _ = view.lensed(Pe, secondary=False)[0]
            if not v1[0]:
                return
            rgb = _STREAK_HOT * (0.4 + 0.6 * k)
            if dots is not None:
                X0, Y0 = _Dots.at(c1[0], r1[0])
                X, Y = _Dots.disc(X0, Y0, 0.6 + 0.6 * k)
                X, Y = dots.add(X, Y, rgb, 0.6)
                self.drawn["streak"].update(zip((X // 2).tolist(), (Y // 4).tolist()))
            else:
                put(c1[0], r1[0], "•", rgb, "streak")

        def jump(e, age):
            """Motion blur of a ship braking out of (or launching into) light speed.

            The head moves along the line x + s*u. Arriving, s_head = -D (1 - tau)^3
            reaches the drop point (s = 0) with zero speed at tau = 1; leaving,
            s_head = D tau^3 starts from rest. The streak is the head's motion blur:
            its length is the head's speed times a blur time, so it is long and thin at
            speed and shrinks to a point as the ship stops. Behind the blur a faint wake
            decays over ~6 M, and the whole thing fades out after arrival."""
            v = math.hypot(e["vx"], e["vz"]) or 1.0
            ux, uz = e["vx"] / v, e["vz"] / v
            D = 90.0
            if e["kind"] == "jumpin":
                blur = 0.32
                T = JUMP_IN
                tau = min(age / T, 1.0)
                head = -D * (1.0 - tau) ** 3
                speed = 3.0 * D * (1.0 - tau) ** 2
                fade = 1.0 if age <= T else max(0.0, 1.0 - (age - T) / (e["life"] - T))
                lo = head - blur * speed - 14.0
            else:
                # A shorter blur: the tail lets go of the start point at tau = 3 * blur,
                # so the streak stretches out of the ship, then snaps loose and leaves.
                blur = 0.1
                T = JUMP_OUT
                tau = min(age / T, 1.0)
                head = D * tau ** 3
                speed = 3.0 * D * tau ** 2
                fade = 1.0 - tau ** 2
                lo = 0.0                                  # nothing behind the ship's start
            tail = max(head - blur * speed, lo)
            if fade <= 0.02:
                return
            sv = np.unique(np.concatenate([np.linspace(lo, head, 40),
                                           np.linspace(tail, head, 24)]))
            bright = np.where(sv >= tail,
                              0.3 + 0.7 * np.clip((sv - tail) / max(head - tail, 1e-6), 0, 1) ** 1.5,
                              0.3 * np.exp((sv - tail) / 6.0))
            if e["kind"] == "jumpout":
                bright = np.where(sv >= tail, bright, 0.0)  # it leaves no wake at the start
            streak(e["x"], e["z"], ux, uz, sv, bright * fade)
            if tau < 1.0:
                head_glow(e["x"] + ux * head, e["z"] + uz * head, fade)

        # Effects
        for e in scene.effects:
            age = scene.clock - e["t0"]
            if e["kind"] in ("jumpin", "jumpout"):
                jump(e, age)
            elif e["kind"] in ("flash", "glint"):
                Pe = cam(e["x"], e["z"])
                (c1, r1, v1, ph1), _ = view.lensed(Pe)
                depth = float(np.linalg.norm(Pe[0] - view.C))
                vis = seen(c1[0], r1[0], ph1[0], depth, planet=not fine) if v1[0] else 0.0
                if vis <= 0.2:
                    continue
                k = 1.0 - age / e["life"]
                base = np.array(e["color"], dtype=float) * max(vis, 0.5)
                if dots is not None:
                    X0, Y0 = _Dots.at(c1[0], r1[0])
                    flash = e["kind"] == "flash"
                    X, Y = _Dots.disc(X0, Y0, (1.6 if k > 0.6 else 0.9) if flash else 0.8)
                    dots.add(X, Y, base, 5, ph1[0], depth)
                    # A ring of sparks thrown outward, thinning as it fades.
                    n = 16 if flash else 4
                    rad = (1.8 + 7.0 * (1.0 - k)) if flash else 1.8
                    ang = np.arange(n) * 2 * np.pi / n + (0.0 if flash else np.pi / 4)
                    keep = rng.random(n) < k
                    X = X0 + rad * np.cos(ang[keep])
                    Y = Y0 + rad * np.sin(ang[keep]) / _DOT_Y
                    dots.add(X, Y, base * k, 5, ph1[0], depth)
                else:
                    rad = 1 + int(2.5 * k) if e["kind"] == "flash" else 1
                    put(c1[0], r1[0], "◆" if k > 0.6 else "*", base)
                    for dc, dr in ((rad, 0), (-rad, 0), (0, 1), (0, -1)):
                        if rng.random() < k:
                            put(c1[0] + dc, r1[0] + dr * max(1, rad // 2), "·", base * k)

        # Ships: a sprite on the primary image, a dim speck on the secondary. Both are
        # depth-tested against the planet and the gas along their own rays.
        for s in scene.ships:
            Q = cam(s.x, s.z)
            # The nose points along the ship's attitude (where its engine pushes), not
            # its velocity: lens a point a little ahead of the nose to get it on screen.
            att = getattr(s, "att", math.atan2(s.vz, s.vx))
            ahead = cam(s.x + 3.0 * math.cos(att), s.z + 3.0 * math.sin(att))
            (pc, pr, pv, pphi), (sc, sr, sv, sphi) = view.lensed(np.vstack([Q, ahead]))
            thrust = min(math.hypot(s.ax, s.az) / 0.0022, 1.0)
            low = s.fuel_frac < 0.25

            if sv[0]:
                vis2 = seen(sc[0], sr[0], sphi[0], 1e9)
                if vis2 > 0.25:
                    speck = np.array([150.0, 158.0, 175.0]) * vis2
                    if dots is not None:
                        X0, Y0 = _Dots.at(sc[0], sr[0])
                        dots.add([X0 - 0.5, X0 + 0.5], [Y0, Y0], speck, 0.5)
                    else:
                        put(sc[0], sr[0], "▪", speck)
            if not pv[0]:
                continue
            c, r = pc[0], pr[0]
            dist = float(np.linalg.norm(Q[0] - view.C))
            vis = seen(c, r, pphi[0], dist, planet=not fine)
            if vis < 0.2:
                continue
            # Depth: 0 on the near side of the hole, 1 a full orbit-radius beyond it.
            far = float(np.clip((dist - view.lens.r_cam) / 18.0, 0.0, 1.0))
            shade = max(vis * (1.0 - 0.4 * far), 0.4)   # dim with distance and gas, never lost

            # Heading in visual space (rows are ASPECT times taller than columns).
            dc, dr = (pc[1] - c, (pr[1] - r) * ASPECT) if pv[1] else (1.0, 0.0)
            hm = math.hypot(dc, dr) or 1.0
            hull = np.array([225.0, 238.0, 255.0])
            nose = np.array([245.0, 250.0, 255.0])
            if low and int(scene.clock * 3) % 2:
                nose = np.array([255.0, 170.0, 80.0])
            glow = np.array([140.0, 195.0, 255.0])
            truss = np.array([110.0, 120.0, 150.0]) * (1 - thrust) + glow * thrust

            # Exhaust leaves straight out the back: thrust is always along the nose.
            plume = None
            if thrust > 0.05 and not (low and rng.random() < 0.45):
                plume = (-dc / hm, -dr / hm)

            if dots is not None:
                X0, Y0 = _Dots.at(c, r)
                # Farther ships draw smaller, and so does everything zoomed out (but a
                # ship never shrinks below ~4 dots long).
                scale = 0.9 * (1.0 - 0.4 * far) * min(max(view.zoom ** 0.6, 0.55), 1.0)
                if plume is not None:
                    n = 2 + int(5 * thrust)
                    i = np.arange(n)
                    keep = rng.random(n) > 0.2
                    i = i[keep]
                    d = (2.6 * scale + 0.6) + 1.1 * i
                    jit = rng.normal(0.0, 0.35, len(i)) * (i > 0)
                    ux_, uy_ = plume
                    X = X0 + ux_ * d - uy_ * jit
                    Y = Y0 + (uy_ * d + ux_ * jit) / _DOT_Y
                    fade = (1.0 - i / (n + 0.5))[:, None]
                    dots.add(X, Y, glow * fade * shade, 1, pphi[0], dist)
                X, Y, part = _ship_dots(X0, Y0, math.atan2(dr, dc), scale)
                pal = np.stack([hull, nose]) * shade
                X, Y = dots.add(X, Y, pal[part], _SHIP_PRIO[part], pphi[0], dist)
                self.drawn["ship"].update(zip((X // 2).tolist(), (Y // 4).tolist()))
                continue

            # Glyph sprites. Plume first, so the sprite draws over its root.
            if plume is not None:
                n = 1 + int(2 * thrust)
                step_c, step_r = plume[0], plume[1] / ASPECT
                for i in range(1, n + 1):
                    g = "•∙·"[min(i - 1, 2)] if rng.random() > 0.2 else "·"
                    fade = 1.0 - (i - 1) / (n + 0.5)
                    d = 1.0 + 1.3 * i            # start behind the sprite's tail
                    put(c + step_c * d, r + step_r * d, g, glow * fade * shade)
            octant = int(round(math.atan2(-dr, dc) / (math.pi / 4))) % 8
            if far > 0.5:
                put(c, r, SHIP_FAR[octant], nose * shade, "ship")
                continue
            for dcol, drow, glyph, part in SHIP_SPRITES[octant]:
                rgb = {"hull": hull, "nose": nose, "truss": truss}[part] * shade
                put(c + dcol, r + drow, glyph, rgb, "ship")

        if dots is not None:
            dots.paint(chars, color)
        if ui:
            ui(chars, color)


# ------------------------------------------------------------ jump streaks
JUMP_IN = 0.6       # s from the streak appearing to the ship arriving (sim.JUMP_IN_TIME)
JUMP_OUT = 0.5      # s for a departing streak to leave
_STREAK_FAINT = np.array([70.0, 90.0, 255.0])      # deep blue at the tail and wake
_STREAK_HOT = np.array([225.0, 235.0, 255.0])      # blue-white at the head


# ------------------------------------------------------------ braille overlays
_DOT_Y = ASPECT / 2        # a dot's height in dot widths (0.5 x 0.525 cell widths)
# Ship shape in dot widths, nose along +x: (part, x0, x1, half-width at x0, at x1).
# Parts: 0 hull, 1 nose cone. The exhaust plume leaves from the hull's back edge.
_SHIP_SHAPE = [
    (0, -2.6, 2.0, 1.5, 1.5),        # hull
    (1, 2.0, 4.6, 1.3, 0.35),        # nose
]
_SHIP_PRIO = np.array([3.0, 4.0])   # which part colors a shared cell


def _behind_planet(p_phi, phi, depth, planet_depth):
    """Is an object at phi along a ray hidden by a planet hit at p_phi on that ray?
    Far apart in phi, the ray's own ordering decides. Close in phi (near the
    camera-hole axis phi barely changes along a ray) the bending between the two is
    negligible, so straight-line distance decides."""
    p_phi = np.asarray(p_phi)
    return np.isfinite(p_phi) & np.where(np.abs(p_phi - phi) > 0.15, p_phi < phi,
                                         depth > planet_depth)


def _ship_dots(X0, Y0, ang, scale):
    """Rasterize the ship centred at dot-space (X0, Y0), nose along screen angle ang
    (y down, visual units). A dot is on if its centre falls inside a part. Parts are
    never thinner than a dot row (half-width 0.55 against a row spacing of 1.05), so a
    thin truss can't slip between dot centres and vanish."""
    R = 5.0 * scale
    xs = np.arange(math.floor(X0 - R), math.ceil(X0 + R) + 1)
    ys = np.arange(math.floor(Y0 - R / _DOT_Y), math.ceil(Y0 + R / _DOT_Y) + 1)
    GX, GY = np.meshgrid(xs, ys)
    ox = GX + 0.5 - X0
    oy = (GY + 0.5 - Y0) * _DOT_Y
    ca, sa = math.cos(ang), math.sin(ang)
    fx = (ox * ca + oy * sa) / scale
    sd = np.abs(-ox * sa + oy * ca)
    part = np.full(GX.shape, -1)
    for k, x0, x1, w0, w1 in _SHIP_SHAPE:
        w = w0 + (w1 - w0) * np.clip((fx - x0) / (x1 - x0), 0, 1)
        part = np.where((fx >= x0) & (fx < x1) & (sd <= np.maximum(w * scale, 0.55)), k, part)
    m = part >= 0
    return GX[m], GY[m], part[m]


class _Dots:
    """Overlay canvas at braille resolution. Dot coordinates: X = 2 col + sub_col,
    Y = 4 row + sub_row, so dot (X, Y) covers [X, X+1) x [Y, Y+1) and a cell's centre
    (col, row) sits at (2 col + 1, 4 row + 2). Dots in one cell OR together into one
    glyph; the cell takes the color of its highest-priority (then brightest) dot."""

    def __init__(self, rows, cols, pdot, planet_depth):
        self.rows, self.cols = rows, cols
        self.pdot, self.planet_depth = pdot, planet_depth
        self.X, self.Y, self.rgb, self.prio = [], [], [], []

    @staticmethod
    def at(c, r):
        return (c + 0.5) * 2.0, (r + 0.5) * 4.0

    @staticmethod
    def disc(X0, Y0, rad):
        xs = np.arange(math.floor(X0 - rad), math.ceil(X0 + rad) + 1)
        ys = np.arange(math.floor(Y0 - rad / _DOT_Y), math.ceil(Y0 + rad / _DOT_Y) + 1)
        GX, GY = np.meshgrid(xs, ys)
        m = (GX + 0.5 - X0) ** 2 + ((GY + 0.5 - Y0) * _DOT_Y) ** 2 <= rad * rad
        return GX[m], GY[m]

    def add(self, X, Y, rgb, prio, phi=None, depth=None):
        """Add dots (float or int dot coords). With phi and depth, dots the planet
        covers along their own ray are dropped. Returns the dots kept."""
        X = np.floor(np.atleast_1d(np.asarray(X, float))).astype(np.int64)
        Y = np.floor(np.atleast_1d(np.asarray(Y, float))).astype(np.int64)
        rgb = np.broadcast_to(np.asarray(rgb, float), (len(X), 3))
        prio = np.broadcast_to(np.asarray(prio, float), (len(X),))
        ok = (X >= 0) & (X < 2 * self.cols) & (Y >= 0) & (Y < 4 * self.rows)
        if phi is not None and self.pdot is not None and ok.any():
            i = ((Y[ok] // 4) * self.cols + X[ok] // 2) * 8 + (Y[ok] % 4) * 2 + X[ok] % 2
            ok[ok] = ~_behind_planet(self.pdot[i], phi, depth, self.planet_depth)
        self.X.append(X[ok])
        self.Y.append(Y[ok])
        self.rgb.append(rgb[ok])
        self.prio.append(prio[ok])
        return X[ok], Y[ok]

    def paint(self, chars, color):
        """Merge the overlay into the frame. Cells it touches keep their own gas or
        planet dots, minus a one-dot halo around the overlay's dots, so a ship in the
        disk stays readable without punching a cell-sized hole in it. Shared cells
        blend colors, overlay dots counting double."""
        if not self.X:
            return
        X = np.concatenate(self.X)
        if len(X) == 0:
            return
        Y = np.concatenate(self.Y)
        rgb = np.concatenate(self.rgb)
        key = np.concatenate(self.prio) * 1000.0 + rgb.sum(axis=1)
        rows, cols = self.rows, self.cols
        cell = (Y // 4) * cols + X // 2
        order = np.lexsort((key, cell))          # by cell, then key: winner last
        cs = cell[order]
        win = order[np.r_[cs[1:] != cs[:-1], True]]
        cw = cell[win]

        # Overlay dots, and their halo (the dots and their 4 neighbours).
        ov = np.zeros((rows * 4, cols * 2), dtype=bool)
        ov[Y, X] = True
        halo = ov.copy()
        halo[1:] |= ov[:-1]
        halo[:-1] |= ov[1:]
        halo[:, 1:] |= ov[:, :-1]
        halo[:, :-1] |= ov[:, 1:]

        # What the touched cells already show, as dots (braille glyphs only).
        flat_c = chars.reshape(-1)
        code = np.array([ord(g) for g in flat_c[cw]], dtype=np.int64) - 0x2800
        under = np.where((code >= 0) & (code < 256), code, 0)
        r_, c_ = cw // cols, cw % cols
        sr, sc = np.meshgrid(np.arange(4), np.arange(2), indexing="ij")
        sr, sc = sr.reshape(-1), sc.reshape(-1)                 # (sub_row, sub_col) order
        yy = r_[:, None] * 4 + sr[None, :]
        xx = c_[:, None] * 2 + sc[None, :]
        under_on = (under[:, None] & _BITS_FLAT[None, :]) > 0
        keep = under_on & ~halo[yy, xx]
        mine = ov[yy, xx]
        bits = (keep | mine) @ _BITS_FLAT
        n_ov = mine.sum(axis=1)[:, None].astype(float)
        n_un = keep.sum(axis=1)[:, None].astype(float)
        flat_rgb = color.reshape(-1, 3)
        mixed = (2 * n_ov * np.clip(rgb[win], 0, 255) + n_un * flat_rgb[cw]) / (2 * n_ov + n_un)
        flat_c[cw] = BRAILLE[bits]
        flat_rgb[cw] = mixed
