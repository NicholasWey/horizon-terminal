"""The scene: what lives around the hole, and the ambient life that keeps it moving."""

import json
import math
from pathlib import Path

import numpy as np

from fluid import Fluid
from ships import A_MAX, Ship
from world import Planet, v_circ, R_ISCO

TIME_SCALE = 28.0          # sim time units (M) per real second
JUMP_IN_TIME = 0.6         # seconds of light-speed streak before a ship appears
LIGHTS_FILE = Path.home() / ".horizon-terminal.json"


class Scene:
    def __init__(self, seed=None, persist=True, demo=False):
        self.rng = np.random.default_rng(seed)
        self.t = 0.0                # sim time
        self.clock = 0.0            # real seconds
        self.fluid = Fluid(self.rng)
        self.planet = Planet(psi0=float(self.rng.uniform(0, 2 * math.pi)))
        self.ships = []
        self.pending = []           # ships still in their jump streak
        self.effects = []
        self.landed = 0
        self.lost = 0
        self.demo = demo
        self.persist = persist
        self._next_spot = 0.5
        self._next_flare = self.rng.uniform(30, 80)
        self._next_ship = self.rng.uniform(8, 20) if demo else self.rng.uniform(40, 90)
        if persist:
            self._load_lights()
        for _ in range(4):
            self._hot_spot()

    # ----------------------------------------------------------------- camera
    @property
    def theta_cam(self):
        """The camera drifts slowly around the hole: one lap every 15 minutes."""
        return 2 * math.pi * self.clock / 900.0

    # ---------------------------------------------------------------- actions
    def drop_ship(self, x, z, vx, vz):
        v = math.hypot(vx, vz)
        if v > 0.6:
            vx, vz = vx * 0.6 / v, vz * 0.6 / v
        self.pending.append((self.clock + JUMP_IN_TIME, x, z, vx, vz))
        self.effects.append({"kind": "jumpin", "t0": self.clock, "x": x, "z": z,
                             "vx": vx, "vz": vz, "life": JUMP_IN_TIME + 0.35})

    def puff_gas(self, x, z):
        """A cloud of cool gas, moving a little slower than orbital speed: it swings
        inward on an eccentric path, spreads under its own pressure and shears out."""
        r = max(math.hypot(x, z), 3.2)
        vc = float(v_circ(r)) * self.rng.uniform(0.78, 0.92)
        self.fluid.deposit(x, z, vc * z / r, -vc * x / r, amount=2.5, heat=0.55, sigma=0.9)

    POUR_RATE = 6.0       # deposit amount per real second while held: ~1.5 puffs' worth

    def pour_gas(self, x, z, real_dt):
        """A steady stream at (x, z): the same cool, sub-orbital gas as a puff, laid
        down a little at a time so holding the button pours a continuous flow."""
        r = max(math.hypot(x, z), 3.2)
        vc = float(v_circ(r)) * self.rng.uniform(0.8, 0.9)
        self.fluid.deposit(x, z, vc * z / r, -vc * x / r,
                           amount=self.POUR_RATE * min(real_dt, 0.1), heat=0.55, sigma=0.7)

    def random_ship(self):
        rng = self.rng
        r = rng.uniform(24, 40)
        psi = rng.uniform(0, 2 * math.pi)
        x, z = r * math.sin(psi), r * math.cos(psi)
        vc = float(v_circ(r))
        speed = vc * rng.uniform(0.55, 1.3)
        ang = rng.normal(0.0, 0.6)          # mostly prograde, sometimes off
        if rng.random() < 0.2:
            ang += math.pi                  # now and then, the wrong way round
        px, pz = z / r, -x / r
        rx, rz = x / r, z / r
        vx = speed * (math.cos(ang) * px + math.sin(ang) * rx)
        vz = speed * (math.cos(ang) * pz + math.sin(ang) * rz)
        self.drop_ship(x, z, vx, vz)

    # ---------------------------------------------------------------- ambient
    def _hot_spot(self):
        """A hot clump in the disk. Differential rotation shears it into an arc,
        and its extra pressure pushes on the gas around it."""
        rng = self.rng
        r = rng.uniform(R_ISCO + 1.0, 13.5)
        psi = rng.uniform(0, 2 * math.pi)
        x, z = r * math.sin(psi), r * math.cos(psi)
        vc = float(v_circ(r))
        self.fluid.deposit(x, z, vc * z / r, -vc * x / r, amount=rng.uniform(0.8, 1.8),
                           heat=rng.uniform(1.0, 1.3), sigma=rng.uniform(0.35, 0.6))

    def _tear(self, s):
        """Tidal disruption: the ship becomes a radial streak of hot dust.
        Spread along r, the pieces feel different gravity and stretch further on their own."""
        r = s.r
        self.fluid.deposit(s.x, s.z, s.vx, s.vz, amount=5.0, heat=1.3, sigma=0.3,
                           along=(s.x / r, s.z / r), stretch=3.5)
        self.effects.append({"kind": "flash", "t0": self.clock, "x": s.x, "z": s.z,
                             "life": 0.9, "color": (255, 170, 90)})
        self.lost += 1

    def _plow(self, s):
        """A crash: the ship hits the planet too fast to land and ploughs up the ground,
        and what is thrown up keeps going the way the ship was going.

        In the planet's frame the ship arrives with v_rel. Split it at the impact point
        into the part along the outward surface normal n (vn < 0, into the ground) and
        the part along the surface (v_t). The ground absorbs most of the inward part
        and the rest skims on, so the momentum carries along

            m = 0.35 |vn| n + v_t      (normalised)

        - Wreckage: the ship itself, two hot clumps downstream along m at 0.8 of the
          impact speed.
        - The ploughed-up curtain: excavated mass growing with impact energy,
          1/2 v_rel^2, thrown along e = 0.6 |vn| n + 0.8 v_t (rebound plus skid) at
          0.35 to 0.65 of the impact speed, plus half the impact speed along m.
        - A shove along m to the gas already there, since a deposit mixes its velocity
          with the local gas by mass and would otherwise lose most of the momentum.

        Everything rides on the planet's orbital velocity too, so the debris stretches
        out along the orbit, ahead of or behind the planet depending on the hit."""
        rng = self.rng
        pl = self.planet
        px, pz = pl.pos(self.t)
        pvx, pvz = pl.vel(self.t)
        dx, dz = s.x - px, s.z - pz
        d = math.hypot(dx, dz) or 1.0
        nx, nz = dx / d, dz / d
        rvx, rvz = s.vx - pvx, s.vz - pvz
        speed = math.hypot(rvx, rvz)
        vn = rvx * nx + rvz * nz
        tx, tz = rvx - vn * nx, rvz - vn * nz
        mx, mz = 0.35 * abs(vn) * nx + tx, 0.35 * abs(vn) * nz + tz
        mm = math.hypot(mx, mz) or 1.0
        mx, mz = mx / mm, mz / mm
        ex = 0.6 * abs(vn) * nx + 0.8 * tx
        ez = 0.6 * abs(vn) * nz + 0.8 * tz
        amount = min(max(35.0 * speed * speed, 1.5), 7.0)
        heat = min(max(0.8 + 2.0 * speed, 0.9), 1.6)
        base = pl.radius + 0.5                   # clear of the ground, even when skimming
        ox, oz = px + nx * base, pz + nz * base

        # The wreck, carried on.
        for lead in (1.0, 2.4):
            v = 0.8 * speed * (0.85 + 0.15 * lead / 2.4)
            self.fluid.deposit(ox + mx * lead, oz + mz * lead, pvx + mx * v, pvz + mz * v,
                               amount=1.0, heat=heat + 0.2, sigma=0.45,
                               along=(mx, mz), stretch=2.2)
        # The ploughed-up curtain.
        n = 4
        for i in range(n):
            # Each clump scatters a little in direction and speed.
            a = math.atan2(ez, ex) + rng.normal(0.0, 0.35)
            ux, uz = math.cos(a), math.sin(a)
            if ux * nx + uz * nz < 0.15:                  # never back into the ground
                ux, uz = ux + nx, uz + nz
                m = math.hypot(ux, uz) or 1.0
                ux, uz = ux / m, uz / m
            f = (i + 0.5) / n
            lift = 0.6 + 1.8 * f                 # how far the clump is from the ground
            v = 0.5 * speed * (0.6 + 0.8 * f)
            carry = 0.5 * speed
            self.fluid.deposit(ox + ux * lift, oz + uz * lift,
                               pvx + ux * v + mx * carry, pvz + uz * v + mz * carry,
                               amount=amount / n, heat=heat, sigma=0.5,
                               along=(ux, uz), stretch=2.0)
        # Shove what is already there along the ship's way.
        kick = 0.5 * speed
        self.fluid.push(ox + mx * 1.5, oz + mz * 1.5, mx * kick, mz * kick, sigma=1.2,
                        heat=0.3 * speed)
        self.effects.append({"kind": "flash", "t0": self.clock, "x": s.x, "z": s.z,
                             "life": 1.1, "color": (255, 210, 150)})
        self.lost += 1

    SHIP_CONTACT = 0.9    # ships touch at this distance (M)
    SHIP_SMASH = 0.06     # closing faster than this (c) destroys both

    def _collide(self, ships, before):
        """Ship-on-ship contact over the last frame. Returns the survivors.

        Between frames each ship moved in a straight line from its old position to its
        new one (near enough over one frame), so their separation was

            d(f) = d0 + f (d1 - d0),      f in [0, 1]

        and the closest approach is at f* = clip(-(d0 . (d1 - d0)) / |d1 - d0|^2, 0, 1).
        Testing that, rather than just the end positions, keeps fast ships from passing
        through each other between frames. On contact, the closing speed along the
        line of centres decides: hard hits destroy both, gentle touches bounce."""
        dead = set()
        n = len(ships)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = ships[i], ships[j]
                if id(a) in dead or id(b) in dead:
                    continue
                ax0, az0 = before.get(id(a), (a.x, a.z))
                bx0, bz0 = before.get(id(b), (b.x, b.z))
                d0x, d0z = bx0 - ax0, bz0 - az0
                d1x, d1z = b.x - a.x, b.z - a.z
                ex, ez = d1x - d0x, d1z - d0z
                e2 = ex * ex + ez * ez
                f = 0.0 if e2 < 1e-12 else min(max(-(d0x * ex + d0z * ez) / e2, 0.0), 1.0)
                C = self.SHIP_CONTACT
                if math.hypot(d0x + f * ex, d0z + f * ez) > C:
                    continue
                # The line of centres at first contact, where |d(f)| = C exactly (at
                # the closest approach they may nearly coincide, and the direction of
                # a tiny separation is noise). Earlier root of
                #   e^2 f^2 + 2 (d0 . e) f + |d0|^2 - C^2 = 0.
                d0e = d0x * ex + d0z * ez
                c0 = d0x * d0x + d0z * d0z - C * C
                if c0 <= 0.0 or e2 < 1e-12:
                    fc = 0.0                                   # already touching
                else:
                    fc = (-d0e - math.sqrt(max(d0e * d0e - e2 * c0, 0.0))) / e2
                    fc = min(max(fc, 0.0), f)
                cx, cz = d0x + fc * ex, d0z + fc * ez
                dist = math.hypot(cx, cz)
                nx, nz = (cx / dist, cz / dist) if dist > 1e-6 else (1.0, 0.0)
                closing = (a.vx - b.vx) * nx + (a.vz - b.vz) * nz
                hx = ax0 + (a.x - ax0) * fc + 0.5 * cx      # where they touched
                hz = az0 + (a.z - az0) * fc + 0.5 * cz
                if closing > self.SHIP_SMASH:
                    self._smash(a, b, hx, hz, nx, nz, closing)
                    dead.add(id(a))
                    dead.add(id(b))
                elif closing > 0.0:
                    # Equal masses, restitution 0.4: each normal velocity changes by
                    # (1 + e) / 2 of the closing speed, in opposite directions.
                    k = 0.7 * closing
                    a.vx -= k * nx
                    a.vz -= k * nz
                    b.vx += k * nx
                    b.vz += k * nz
                    self.effects.append({"kind": "glint", "t0": self.clock, "x": hx, "z": hz,
                                         "life": 0.5, "color": (200, 220, 255)})
        return [s for s in ships if id(s) not in dead]

    def _smash(self, a, b, hx, hz, nx, nz, closing):
        """Two ships destroyed together. Momentum is conserved: equal masses, so the
        wreckage moves at their average velocity, and the closing speed is spent
        throwing it out sideways (perpendicular to the line of centres) and heating it."""
        rng = self.rng
        cvx, cvz = 0.5 * (a.vx + b.vx), 0.5 * (a.vz + b.vz)
        px, pz = -nz, nx
        heat = min(1.1 + 2.0 * closing, 1.7)
        for side in (-1.0, 1.0):
            v = 0.35 * closing * rng.uniform(0.7, 1.3)
            ox = side * px + rng.normal(0.0, 0.3) * nx
            oz = side * pz + rng.normal(0.0, 0.3) * nz
            m = math.hypot(ox, oz) or 1.0
            ox, oz = ox / m, oz / m
            self.fluid.deposit(hx + ox * 0.6, hz + oz * 0.6, cvx + ox * v, cvz + oz * v,
                               amount=2.0, heat=heat, sigma=0.4, along=(ox, oz), stretch=2.0)
        self.effects.append({"kind": "flash", "t0": self.clock, "x": hx, "z": hz,
                             "life": 1.0, "color": (255, 200, 140)})
        self.lost += 2

    # ----------------------------------------------------------------- update
    def update(self, real_dt):
        real_dt = min(real_dt, 0.1)
        dt = real_dt * TIME_SCALE
        self.clock += real_dt
        self.t += dt
        rng = self.rng

        self.fluid.step(dt, self.planet.pos(self.t))

        # Ships finishing their jump
        still = []
        for p in self.pending:
            if self.clock >= p[0]:
                self.ships.append(Ship(*p[1:]))
                self.effects.append({"kind": "flash", "t0": self.clock, "x": p[1], "z": p[2],
                                     "life": 0.45, "color": (210, 230, 255)})
            else:
                still.append(p)
        self.pending = still

        alive = []
        before = {id(s): (s.x, s.z) for s in self.ships}
        for s in self.ships:
            # Exhaust pushes the gas it blows through, and warms it a little.
            thrust = math.hypot(s.ax, s.az)
            if thrust > 0.1 * A_MAX:
                ux, uz = s.ax / thrust, s.az / thrust
                k = 0.012 * thrust / A_MAX
                self.fluid.push(s.x - ux * 0.9, s.z - uz * 0.9, -ux * k, -uz * k,
                                sigma=0.6, heat=0.02 * thrust / A_MAX)
            ev = s.step(dt, self.t, self.planet)
            if ev is None:
                alive.append(s)
            elif ev[0] == "landed":
                self.planet.land(self.t, s.x, s.z, rng)
                self.landed += 1
                self.effects.append({"kind": "glint", "t0": self.clock, "x": s.x, "z": s.z,
                                     "life": 1.2, "color": (255, 235, 170)})
                if self.persist:
                    self._save_lights()
            elif ev[0] == "torn":
                self._tear(s)
            elif ev[0] == "crashed":
                self._plow(s)
            elif ev[0] == "left":
                self.effects.append({"kind": "jumpout", "t0": self.clock, "x": s.x, "z": s.z,
                                     "vx": s.vx, "vz": s.vz, "life": 0.5})
                self.effects.append({"kind": "flash", "t0": self.clock, "x": s.x, "z": s.z,
                                     "life": 0.3, "color": (170, 200, 255)})
        self.ships = self._collide(alive, before)

        # Ambient life
        if self.clock >= self._next_spot:
            self._hot_spot()
            self._next_spot = self.clock + rng.uniform(2.5, 6.0)
        if self.clock >= self._next_flare:
            self.fluid.heat_inner(rng.uniform(0.12, 0.25))
            self._next_flare = self.clock + rng.uniform(45, 140)
        if self.clock >= self._next_ship:
            self.random_ship()
            self._next_ship = self.clock + (rng.uniform(10, 25) if self.demo else rng.uniform(90, 240))

        self.effects = [e for e in self.effects if self.clock - e["t0"] < e["life"]]

    # ------------------------------------------------------------ persistence
    def _load_lights(self):
        try:
            data = json.loads(LIGHTS_FILE.read_text())
            self.planet.lights = {tuple(v) for v in data.get("lights", [])}
            self.landed = int(data.get("landed", 0))
            self.lost = int(data.get("lost", 0))
        except (OSError, ValueError):
            pass

    def _save_lights(self):
        try:
            LIGHTS_FILE.write_text(json.dumps({
                "lights": sorted(self.planet.lights),
                "landed": self.landed,
                "lost": self.lost,
            }))
        except OSError:
            pass

    def reset_record(self):
        """Forget every landing: the city lights they built and the landed and lost
        counts. Saved at once, so quitting uncleanly can't bring them back. (The
        planet's own small towns come from its terrain and stay.)"""
        self.planet.lights = set()
        self.landed = 0
        self.lost = 0
        self.save()

    def save(self):
        if self.persist:
            self._save_lights()
