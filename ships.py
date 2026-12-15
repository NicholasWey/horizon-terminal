"""Ships that drop out of light speed and try to reach the planet.

Each ship has a small guidance law, finite thrust and a finite delta-v budget.
Nothing about success is scripted: the hole decides. Plain floats here, not
numpy, because there are only ever a handful of ships.

Guidance, in three regimes:

  climb   Hold a near-circular orbit and spiral toward a target radius. The target
          is the planet's radius, shifted for phasing: if the planet is ahead, aim
          lower (faster orbit) to catch up; if it is behind, aim higher.
  close   Within a few radii of the planet: a velocity-loop rendezvous with
          differential-gravity feedforward.
  drift   Out of propellant. A faint drag bleeds energy until the hole takes it.

Ships keep the direction they were dropped in. The planet orbits prograde, so a
retrograde ship can only land by reversing its orbit. Reversing in place costs
2 v_c plus gravity losses; reversing at the top of a high ellipse, where the ship
is nearly still, costs far less (MATH.md section 11):

  retro     Circularize the wrong way round, then add up the cost of the turn.
  raise     Burn along the velocity until the apoapsis reaches the planned ra,
            chosen (with the turn's periapsis) so the ship comes down on the planet.
  coast     Sail out, engines off.
  turn      Around apoapsis (the burn is centered on it): reverse onto a prograde
            ellipse that dips to where the planet will be.
  fall      Engines off on the way down, then the normal guidance takes over.
  stranded  The turn is not affordable: engines off, circling the wrong way
            while the orbit slowly decays.
"""

import math

A_MAX = 0.0022        # max thrust acceleration (c^2 / M units)
SLEW = 0.08           # attitude slew rate, rad per M: a half turn in ~40 M (~1.4 s)
DELTA_V = 0.55        # propellant budget, as delta-v
R_TIDE = 4.2          # torn apart inside this radius
R_LEAVE = 70.0        # jumps back out beyond this radius
R_SAFE = 15.0         # midcourse corrections never lower periapsis below this
R_APO_MAX = 64.0      # retrograde ships turn around at the top of an ellipse up to this high


def _grav(x, z, vx, vz):
    r2 = x * x + z * z
    r = math.sqrt(r2)
    h = x * vz - z * vx
    mag = 1.0 / r2 + 3.0 * h * h / (r2 * r2)
    return -mag * x / r, -mag * z / r


def _vc(r):
    return math.sqrt(1.0 / max(r - 3.0, 1e-3))


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def _apoapsis(r, vr, vt):
    """Apoapsis of the orbit through (r, vr, vt) under this module's force.

    The force -(1/r^2 + 3 h^2/r^4) r_hat comes from V = -1/r - h^2/r^3, so
    E = v^2/2 - 1/r - h^2/r^3 is conserved. At an apsis v = h/r, so apsides are
    roots of f(x) = h^2/(2 x^2) - 1/x - h^2/x^3 - E. Here f(r) = -vr^2/2 <= 0;
    step outward until f turns positive, then bisect."""
    h2 = (r * vt) ** 2
    E = 0.5 * (vr * vr + vt * vt) - 1.0 / r - h2 / r ** 3

    def f(x):
        return h2 / (2 * x * x) - 1.0 / x - h2 / x ** 3 - E

    lo, hi = r, r * 1.1
    while f(hi) <= 0.0:
        lo, hi = hi, hi * 1.1
        if hi > 400.0:
            return math.inf
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    return hi


def _arc(rp, ra, n=48):
    """The orbit with apsides rp < ra under this module's force, exactly.

    Both apsides satisfy E = h^2/(2r^2) - 1/r - h^2/r^3; subtracting gives h^2.
    Half the radial period and the angle swept between apsides are integrals of
    dr / vr and (h/r^2) dr / vr. With r = m - d cos(eta) the sin(eta) from dr cancels
    the square-root zeros of vr at both ends, so a midpoint rule is accurate.
    Returns (h, time from rp to ra, angle swept from rp to ra)."""
    h2 = (1.0 / rp - 1.0 / ra) / (0.5 / rp**2 - 1.0 / rp**3 - 0.5 / ra**2 + 1.0 / ra**3)
    h = math.sqrt(h2)
    E = 0.5 * h2 / rp**2 - 1.0 / rp - h2 / rp**3
    m, d = 0.5 * (ra + rp), 0.5 * (ra - rp)
    T = sweep = 0.0
    for k in range(n):
        eta = math.pi * (k + 0.5) / n
        r = m - d * math.cos(eta)
        vr2 = 2.0 * (E - 0.5 * h2 / r**2 + 1.0 / r + h2 / r**3)
        dt = d * math.sin(eta) / math.sqrt(max(vr2, 1e-12)) * (math.pi / n)
        T += dt
        sweep += h / (r * r) * dt
    return h, T, sweep


def _to_periapsis(r, vr, vt, n=32):
    """Time, angle and radius from the current state (falling inward) to periapsis,
    exactly for this force. Returns None if the orbit dips inside r = 3 (it would plunge).
    Periapsis: the largest root below r of h^2/(2x^2) - 1/x - h^2/x^3 - E; then
    r = rp + (r_now - rp)(1 - cos eta)/2 absorbs the square-root zero at rp."""
    h2 = (r * vt) ** 2
    h = math.sqrt(h2)
    E = 0.5 * (vr * vr + vt * vt) - 1.0 / r - h2 / r**3

    def f(x):
        return h2 / (2 * x * x) - 1.0 / x - h2 / x**3 - E

    hi, lo = r, r * 0.95
    while f(lo) <= 0.0:
        hi, lo = lo, lo * 0.95
        if lo < 3.0:
            return None
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    rp = hi
    T = sweep = 0.0
    half = 0.5 * (r - rp)
    for k in range(n):
        eta = math.pi * (k + 0.5) / n
        x = rp + half * (1.0 - math.cos(eta))
        vr2 = 2.0 * (E - 0.5 * h2 / x**2 + 1.0 / x + h2 / x**3)
        dt = half * math.sin(eta) / math.sqrt(max(vr2, 1e-12)) * (math.pi / n)
        T += dt
        sweep += h / (x * x) * dt
    return T, sweep, rp


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Ship:
    _next_id = 0

    def __init__(self, x, z, vx, vz):
        self.x, self.z, self.vx, self.vz = x, z, vx, vz
        self.fuel = DELTA_V
        self.ax = self.az = 0.0        # last applied thrust (along the nose), for the plume
        # Attitude: the nose's angle in the (x, z) plane. The engine pushes along it, so
        # the ship has to turn its nose toward where it wants to accelerate (exhaust
        # out the back) before it can burn. It arrives pointing along its velocity.
        self.att = math.atan2(vz, vx)
        r = math.hypot(x, z)
        vt = (vx * z - vz * x) / r     # along the prograde direction (z, -x) / r
        self.sense = -1 if vt < -0.02 else 1
        self.mode = "retro" if self.sense < 0 else "climb"
        self.r_hold = _clamp(r, 9.0, 40.0)
        self.h_goal = None             # midcourse correction target (angular momentum)
        self.next_fix = 0.0
        self.id = Ship._next_id
        Ship._next_id += 1

    @property
    def r(self):
        return math.hypot(self.x, self.z)

    @property
    def fuel_frac(self):
        return self.fuel / DELTA_V

    def _command(self, t, planet):
        x, z, vx, vz = self.x, self.z, self.vx, self.vz
        r = math.hypot(x, z)
        if self.fuel <= 0.0:
            self.mode = "drift"
            return 0.0, 0.0
        if self.mode == "stranded":
            return 0.0, 0.0
        px, pz = planet.pos(t)
        dx, dz = px - x, pz - z
        dist = math.hypot(dx, dz)

        if self.sense > 0 and (dist < 7.0 or self.mode == "close"):
            self.mode = "close"
            if dist > 11.0:
                self.mode = "climb"
            else:
                Vx, Vz = planet.vel(t)
                # Desired closing velocity: proportional to range, capped.
                k = min(0.012, 0.035 / max(dist, 1e-6))
                wx, wz = Vx + k * dx, Vz + k * dz
                gpx, gpz = _grav(px, pz, Vx, Vz)
                gsx, gsz = _grav(x, z, vx, vz)
                ax = 0.03 * (wx - vx) + (gpx - gsx)
                az = 0.03 * (wz - vz) + (gpz - gsz)
                return ax, az

        # Climb: radial / prograde frame
        rhx, rhz = x / r, z / r
        pgx, pgz = z / r, -x / r
        vr = vx * rhx + vz * rhz
        vt = vx * pgx + vz * pgz

        if self.sense < 0:
            if self.mode == "retro":
                vc = _vc(r)
                if abs(vt + vc) < 0.06 * vc and abs(vr) < 0.01:          # circular
                    if self._plan(r, t, planet):
                        self.mode = "raise"
                    else:
                        self.mode = "stranded"
                        return 0.0, 0.0
                else:
                    return self._hold(r, vr, vt, self.r_hold, -1)
            if self.mode == "raise":
                if _apoapsis(r, vr, vt) >= self.ra:
                    self.mode = "coast"
                    return 0.0, 0.0
                v = math.hypot(vx, vz)
                return A_MAX * vx / v, A_MAX * vz / v
            if self.mode == "coast":
                # Center the finite turn burn on apoapsis, where the plan puts an
                # instant one: start when apoapsis is half a burn away.
                # (Right after the raise the ship sits at its new periapsis, where vr is
                # ~0 too: only the top of the arc counts.)
                if r < 0.8 * self.ra:
                    return 0.0, 0.0
                a_r = -(1.0 / (r * r) + 3.0 * (r * vt) ** 2 / r**4) + vt * vt / r
                if vr > 0.0 and vr / max(-a_r, 1e-9) > 0.5 * self.turn_time:
                    return 0.0, 0.0
                self.mode = "turn"
            # turn: a steady tangential burn delivering the planned delta-v, onto the
            # prograde return orbit (rp, ra). Gravity is weak up here (1/r^2 ~ 3e-4).
            if vt >= self.h_ret / self.ra:
                self.sense, self.mode = 1, "fall"
                return 0.0, 0.0
            return A_MAX * pgx, A_MAX * pgz

        if self.mode == "fall":
            if vr < 0.0 and dist > 7.0:
                return self._midcourse(r, vt, t, planet)
            self.mode = "climb"
        # Phasing. Lower orbits are faster, so a ship catches a planet that is ahead by
        # dropping a few radii. Going around is cheaper than climbing high and waiting,
        # so only a planet that is just slightly behind is met from above.
        d = (planet.psi(t) - math.atan2(x, z)) % (2 * math.pi)   # how far the planet leads
        if d > 2 * math.pi - 0.8:
            d -= 2 * math.pi
        r_t = planet.r - _clamp(2.5 * d, -3.0, 5.5)
        return self._hold(r, vr, vt, r_t, 1)

    def _plan(self, r0, t, planet):
        """Choose the apoapsis ra and the post-turn periapsis rp so the ship comes
        down where the planet will be. Out: a retrograde half orbit r0 -> ra (angle
        falls by sweep1). Back: a prograde half orbit ra -> rp (angle rises by
        sweep2). ra moves the arrival time over ~6 rad of planet motion, rp fine-tunes
        it. Among plans the fuel can pay for, take the smallest miss.
        Returns False when no plan is affordable."""
        here = math.atan2(self.x, self.z)
        vc0 = _vc(r0)
        best = None
        for ra in range(int(max(40.0, r0 + 8.0)), int(R_APO_MAX) + 1):
            h1, T1, sw1 = _arc(r0, ra, n=24)
            raise_dv = h1 / r0 - vc0
            for k in range(13):
                rp = planet.r - 3.0 + 0.5 * k
                h2, T2, sw2 = _arc(rp, ra, n=24)
                turn_dv = h1 / ra + h2 / ra
                arrive_dv = h2 / rp - _vc(rp)
                cost = 1.15 * (raise_dv + turn_dv + arrive_dv) + 0.06
                if cost > self.fuel:
                    continue
                # Burns are centered on their apsides: the raise starts now, so the
                # orbit's periapsis is where the ship is half a raise-burn from now.
                t_half = 0.5 * raise_dv / A_MAX
                t_go = t_half + T1 + T2
                arrive = here - vc0 * t_half / r0 - sw1 + sw2
                miss = abs(_wrap(planet.psi(t + t_go) - arrive))
                if best is None or miss < best[0]:
                    best = (miss, ra, rp, turn_dv / A_MAX)
        if best is None:
            return False
        _, self.ra, self.rp, self.turn_time = best
        # The return orbit, for the turn to steer onto: h and E from its apsides.
        h2 = (1.0 / self.rp - 1.0 / self.ra) / (0.5 / self.rp**2 - 1.0 / self.rp**3
                                                 - 0.5 / self.ra**2 + 1.0 / self.ra**3)
        self.h_ret = math.sqrt(h2)
        return True

    def _lead(self, r, vr, vt, t, planet):
        """How far the planet will be ahead of the ship when it reaches periapsis."""
        p = _to_periapsis(r, vr, vt)
        if p is None:
            return None
        T, sweep, _ = p
        return _wrap(planet.psi(t + T) - (math.atan2(self.x, self.z) + sweep))

    def _midcourse(self, r, vt, t, planet):
        """On the way down: every so often predict where the planet will be at
        periapsis and correct the angular momentum with a small tangential burn
        (a Newton step, slope by finite difference)."""
        rhx, rhz = self.x / r, self.z / r
        vr = self.vx * rhx + self.vz * rhz
        pgx, pgz = self.z / r, -self.x / r
        if self.h_goal is None and t >= self.next_fix and r > planet.r + 8.0:
            self.next_fix = t + 80.0
            lead = self._lead(r, vr, vt, t, planet)
            eps = 0.002
            lead2 = self._lead(r, vr, vt + eps, t, planet)
            if lead is not None and lead2 is not None and abs(lead) > 0.03:
                slope = _wrap(lead2 - lead) / eps
                if abs(slope) > 1e-6:
                    dvt = _clamp(-lead / slope, -0.03, 0.03)
                    # Never buy phase with safety: keep periapsis well clear of the hole.
                    for _ in range(6):
                        q = _to_periapsis(r, vr, vt + dvt)
                        if dvt >= 0.0 or (q is not None and q[2] >= R_SAFE):
                            break
                        dvt *= 0.5
                    else:
                        dvt = 0.0
                    if dvt:
                        self.h_goal = r * (vt + dvt)
        if self.h_goal is not None:
            err = self.h_goal - r * vt
            if abs(err) < 0.002:
                self.h_goal = None
                return 0.0, 0.0
            at = _clamp(0.05 * err / r, -A_MAX, A_MAX)
            return at * pgx, at * pgz
        return 0.0, 0.0

    def _hold(self, r, vr, vt, r_t, sense):
        """Velocity loop toward a circular orbit at r_t, in direction sense. The
        radial part is served first: mid-flip it is all that holds the ship up."""
        if r > 3.3:
            vt_des = sense * _vc(r) * (1.0 + 0.35 * _clamp((r_t - r) / r, -0.3, 0.3))
        else:
            vt_des = 2.0 * sense
        vr_des = _clamp(0.004 * (r_t - r), -0.025, 0.025)
        k = 0.03
        ar = _clamp(k * (vr_des - vr), -A_MAX, A_MAX)
        at_max = math.sqrt(max(A_MAX * A_MAX - ar * ar, 0.0))
        at = _clamp(k * (vt_des - vt), -at_max, at_max)
        rhx, rhz = self.x / r, self.z / r
        pgx, pgz = self.z / r, -self.x / r
        return ar * rhx + at * pgx, ar * rhz + at * pgz

    def step(self, dt, t, planet):
        """Advance by dt. Returns None or an event tuple."""
        r = self.r
        dil = _clamp((1.0 - 2.0 / r) / (1.0 - 2.0 / 6.0), 0.03, 1.0) if r < 6.0 else 1.0
        dt *= dil
        n = int(_clamp(math.ceil(dt / (0.03 * r ** 1.5)), 1, 30))
        h = dt / n
        for i in range(n):
            ax, az = self._command(t + i * h, planet)
            a = min(math.hypot(ax, az), A_MAX)
            if a > 1e-7:
                # Slew the nose toward the commanded direction, then burn along the
                # nose, throttled by cos(error): nothing until within 90 degrees,
                # full thrust once lined up.
                err = _wrap(math.atan2(az, ax) - self.att)
                self.att = _wrap(self.att + _clamp(err, -SLEW * h, SLEW * h))
                a *= max(math.cos(_wrap(math.atan2(az, ax) - self.att)), 0.0) ** 2
                ax, az = a * math.cos(self.att), a * math.sin(self.att)
            else:
                ax = az = a = 0.0
            burn = a * h
            if burn > self.fuel:
                s = self.fuel / burn if burn > 0 else 0.0
                ax, az, burn = ax * s, az * s, self.fuel
            self.fuel -= burn
            self.ax, self.az = ax, az
            gx, gz = _grav(self.x, self.z, self.vx, self.vz)
            if self.mode in ("drift", "stranded"):
                drag = 4e-4 if self.mode == "drift" else 6e-5     # stranded: a slow decay
                gx -= drag * self.vx
                gz -= drag * self.vz
            self.vx += (gx + ax) * h
            self.vz += (gz + az) * h
            self.x += self.vx * h
            self.z += self.vz * h

            r = self.r
            if r < R_TIDE:
                return ("torn",)
            if r > R_LEAVE:
                return ("left",)
            px, pz = planet.pos(t + (i + 1) * h)
            if math.hypot(px - self.x, pz - self.z) < planet.radius + 0.4:
                pvx, pvz = planet.vel(t + (i + 1) * h)
                if math.hypot(self.vx - pvx, self.vz - pvz) > 0.08:
                    return ("crashed",)
                return ("landed",)
        return None
