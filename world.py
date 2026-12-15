"""Gravity, the polar grid, disk temperature, and the planet. (The gas is in fluid.py.)

Everything lives in the disk plane y = 0, stored as (x, z) world coordinates.
Azimuth psi = atan2(x, z), increasing in the right-handed sense about +y.
Prograde (the way the disk turns) is +psi.

Gravity is the effective force that reproduces Schwarzschild orbits exactly
(derivation in MATH.md):

    a = -(1/r^2 + 3 h^2 / r^4) r_hat,     h = |r x v|

The time variable is the orbiting body's proper time.
"""

import math
import numpy as np

R_ISCO = 6.0
R_GRID_MIN = 2.0
R_GRID_MAX = 48.0
N_R = 160
N_PSI = 512

LOG_R0 = math.log(R_GRID_MIN)
LOG_SPAN = math.log(R_GRID_MAX) - LOG_R0


def v_circ(r):
    """Circular orbit speed under the effective force. Real only for r > 3."""
    return np.sqrt(1.0 / np.maximum(r - 3.0, 1e-3))


def omega(r):
    return v_circ(r) / r


def grav(x, z, vx, vz):
    r2 = x * x + z * z
    r = np.sqrt(r2)
    h = x * vz - z * vx
    mag = 1.0 / r2 + 3.0 * h * h / (r2 * r2)
    return -mag * x / r, -mag * z / r


def r_index(r):
    """Fractional radial cell of the log-spaced polar grid."""
    return (np.log(np.maximum(r, R_GRID_MIN)) - LOG_R0) / LOG_SPAN * N_R


def grid_radii():
    return np.exp(LOG_R0 + (np.arange(N_R) + 0.5) / N_R * LOG_SPAN)


def disk_temperature(r):
    """Relative disk temperature, 1 near the inner edge, falling as r^-3/4."""
    return np.clip((R_ISCO / np.maximum(r, 1e-3)) ** 0.75, 0.0, 1.2)



def _blur(g):
    """3x3 box blur: wraps in psi, clamps in r."""
    s = g + np.roll(g, 1, axis=1) + np.roll(g, -1, axis=1)
    up = np.vstack([s[:1], s[:-1]])
    dn = np.vstack([s[1:], s[-1:]])
    return (s + up + dn) / 9.0



# Terrain: a fixed sum of plane waves over the unit sphere, amplitude ~ 1/frequency so
# the low frequencies make continents and the high ones make coastlines. Height > 0
# is land. Sea level sits at the 62nd percentile: about 38% land, like Earth's 29%
# plus a little extra so continents read at a few dozen dots across.
_TR = np.random.default_rng(11)
_TDIR = _TR.normal(size=(18, 3))
_TDIR /= np.linalg.norm(_TDIR, axis=1, keepdims=True)
_TFREQ = _TR.uniform(1.6, 7.0, 18)
_TPHASE = _TR.uniform(0.0, 2 * np.pi, 18)
_TAMP = 1.0 / _TFREQ


def _raw_height(n):
    return np.sin((n @ _TDIR.T) * _TFREQ + _TPHASE) @ _TAMP


_sample = _TR.normal(size=(20000, 3))
_SEA = float(np.quantile(_raw_height(_sample / np.linalg.norm(_sample, axis=1, keepdims=True)), 0.62))


def terrain(n):
    """Height above sea level at unit body-frame normals n (..., 3). > 0 is land."""
    return _raw_height(n) - _SEA


def latlon_normal(lat, lon):
    """Body-frame unit normal for latitude / longitude (lon = atan2(x, z))."""
    c = np.cos(lat)
    return np.stack([c * np.sin(lon), np.sin(lat), c * np.cos(lon)], axis=-1)


class Planet:
    """A small world on a circular orbit. Ships that make it here light it up."""

    def __init__(self, r=22.0, radius=2.0, psi0=2.2):
        self.r = r
        self.radius = radius
        self.psi0 = psi0
        self.om = float(omega(r))
        self.vc = float(v_circ(r))
        self.spin_rate = 2 * math.pi / 520.0
        self.lights = set()        # (lat_bin, lon_bin)
        self.glints = []           # (t_born, lat, lon)

    LAT_BINS = 10
    LON_BINS = 24

    def psi(self, t):
        return self.psi0 + self.om * t

    def pos(self, t):
        p = self.psi(t)
        return self.r * math.sin(p), self.r * math.cos(p)

    def vel(self, t):
        p = self.psi(t)
        return self.vc * math.cos(p), -self.vc * math.sin(p)

    def spin(self, t):
        return self.spin_rate * t

    def land(self, t, ship_x, ship_z, rng):
        """Record a landing where the ship touched down."""
        px, pz = self.pos(t)
        lon = math.atan2(ship_x - px, ship_z - pz) - self.spin(t)
        lat = float(np.clip(rng.normal(0.0, 0.45), -1.2, 1.2))
        lb = int((lat / math.pi + 0.5) * self.LAT_BINS) % self.LAT_BINS
        ob = int((lon / (2 * math.pi)) % 1.0 * self.LON_BINS) % self.LON_BINS
        self.lights.add(self.nearest_land_bin(lb, ob))
        self.glints.append((t, ship_x, ship_z))

    def bin_normal(self, lb, ob):
        lat = (np.asarray(lb) + 0.5) / self.LAT_BINS * math.pi - math.pi / 2
        lon = (np.asarray(ob) + 0.5) / self.LON_BINS * 2 * math.pi
        return latlon_normal(lat, lon)

    def nearest_land_bin(self, lb, ob):
        """Ships set down on land: the light bin nearest (lb, ob) whose centre is land."""
        LB, OB = np.meshgrid(np.arange(self.LAT_BINS), np.arange(self.LON_BINS), indexing="ij")
        n = self.bin_normal(LB, OB)
        land = terrain(n) > 0
        if land[lb, ob] or not land.any():
            return (lb, ob)
        near = n @ self.bin_normal(lb, ob)                # cos of the angle between them
        k = np.argmax(np.where(land, near, -2.0))
        return (int(LB.flat[k]), int(OB.flat[k]))
