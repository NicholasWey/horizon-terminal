import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lens import B_CRIT, LensTable  # noqa: E402
from render import Renderer, View, rot_y  # noqa: E402
from ships import Ship  # noqa: E402
from sim import Scene  # noqa: E402
from term import parse  # noqa: E402
from fluid import Fluid  # noqa: E402
from world import Planet, grav, v_circ  # noqa: E402


@pytest.fixture(scope="module")
def lens():
    return LensTable(120.0)


# ------------------------------------------------------------------- light
def test_shadow_edge_is_at_critical_impact_parameter(lens):
    below = lens.b < B_CRIT - 0.03
    above = lens.b > B_CRIT + 0.03
    assert not lens.escaped[below].any()
    assert lens.escaped[above].all()


def exact_phi_inf(b, r0=120.0):
    """Total in-plane angle swept from the camera to infinity, by direct quadrature."""
    F = lambda u: 1 / b**2 - u**2 + 2 * u**3  # noqa: E731
    roots = np.roots([2, -1, 0, 1 / b**2])
    up = min(r.real for r in roots if abs(r.imag) < 1e-12 and r.real > 0)

    def leg(ua):
        t = np.linspace(0, math.sqrt(up - ua), 200001)[1:]
        return np.trapezoid(2 * t / np.sqrt(F(up - t**2)), t)

    return leg(1 / r0) + leg(0.0)


@pytest.mark.parametrize("b", [8.0, 20.0, 50.0])
def test_lens_table_matches_quadrature(lens, b):
    k = int(np.argmin(abs(lens.b - b)))
    assert lens.phi_inf[k] == pytest.approx(exact_phi_inf(lens.b[k]), abs=2e-4)


def test_sky_inverse_round_trips(lens):
    k = np.searchsorted(lens.b, [7.0, 15.0, 40.0])
    b_back = lens.b_for_sky(lens.phi_inf[k])
    assert b_back == pytest.approx(lens.b[k], abs=0.05)


def test_point_lens_finds_the_ray_through_the_point(lens):
    b = 12.0
    phi = 2.0
    u = float(lens.u_at(b, phi))
    assert lens.solve_b(phi, u)[0] == pytest.approx(b, abs=0.05)


# ------------------------------------------------------------------ orbits
def orbit(x, z, vx, vz, T, dt=0.05):
    rs = []
    for _ in range(int(T / dt)):
        ax, az = grav(x, z, vx, vz)
        vx += ax * dt
        vz += az * dt
        x += vx * dt
        z += vz * dt
        rs.append(math.hypot(x, z))
    return np.array(rs)


def test_circular_orbit_holds_radius():
    r = 10.0
    vc = float(v_circ(r))
    rs = orbit(0.0, r, vc, 0.0, T=3 * 2 * math.pi * r / vc)
    assert rs.max() - rs.min() < 0.05


def binet_periapsis_advance(h, rp):
    """Integrate u'' + u = 1/h^2 + 3u^2 in phi (RK4) from periapsis to the next one."""
    u, w, phi, d = 1 / rp, 0.0, 0.0, 1e-4
    f = lambda uu: 1 / h**2 + 3 * uu * uu - uu  # noqa: E731
    while True:
        k1u, k1w = w, f(u)
        k2u, k2w = w + d / 2 * k1w, f(u + d / 2 * k1u)
        k3u, k3w = w + d / 2 * k2w, f(u + d / 2 * k2u)
        k4u, k4w = w + d * k3w, f(u + d * k3u)
        w_new = w + d / 6 * (k1w + 2 * k2w + 2 * k3w + k4w)
        u += d / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)
        phi += d
        if phi > 1.0 and w > 0 >= w_new:          # u at a maximum: periapsis
            return phi - 2 * math.pi
        w = w_new


def test_effective_force_reproduces_binet_precession():
    """The Cartesian force a = -(1/r^2 + 3h^2/r^4) r_hat must give the same orbit as
    the GR orbit equation u'' + u = M/h^2 + 3Mu^2. Strong field, so the advance is big."""
    rp = 12.0
    h = 4.2
    x, z, vx, vz = 0.0, rp, h / rp, 0.0
    dt = 0.01
    peri = []
    rprev2 = rprev = prev = None
    for _ in range(400000):
        ax, az = grav(x, z, vx, vz)
        vx += ax * dt
        vz += az * dt
        x += vx * dt
        z += vz * dt
        r = math.hypot(x, z)
        if rprev2 is not None and rprev is not None and rprev < rprev2 and rprev < r:
            peri.append(prev)
            if len(peri) == 2:
                break
        rprev2, rprev, prev = rprev, r, math.atan2(x, z)
    # vx > 0 at z > 0 is prograde (+psi), so the advance is how far past a full turn
    # the second periapsis lands.
    swept = (peri[1] - peri[0]) % (2 * math.pi)
    assert swept == pytest.approx(binet_periapsis_advance(h, rp), abs=0.01)
    assert swept > 0.5                              # far from Newtonian (which gives 0)


def _fly(ship, planet, limit=90000.0):
    t = 0.0
    while t < limit:
        ev = ship.step(28 / 24, t, planet)
        t += 28 / 24
        if ev:
            return ev[0]
    return "alive"


def test_orbit_arc_matches_schwarzschild_apsidal_angle():
    """Near-circular orbits sweep pi / sqrt(1 - 6/r) from periapsis to apoapsis."""
    from ships import _arc
    for r in (12.0, 22.0, 40.0):
        _, _, sweep = _arc(r, r * 1.01)
        assert sweep == pytest.approx(math.pi / math.sqrt(1 - 6 / r), rel=0.01)


def test_apoapsis_is_exact_for_this_force():
    """Launch from periapsis with the arc's own h: the predicted apoapsis is the arc's."""
    from ships import _apoapsis, _arc
    h, _, _ = _arc(20.0, 50.0)
    assert _apoapsis(20.0, 0.0, h / 20.0) == pytest.approx(50.0, rel=1e-3)


def test_retrograde_ship_keeps_its_direction_then_turns_and_lands():
    from ships import Ship
    planet = Planet(psi0=0.0)
    r = 30.0
    vc = float(v_circ(r))
    s = Ship(0.0, r, -vc, 0.0)                       # prograde is +x here, so this is backwards
    assert s.sense == -1
    seen = set()
    t = 0.0
    ev = None
    while t < 90000 and ev is None:
        ev = s.step(28 / 24, t, planet)
        seen.add(s.mode)
        t += 28 / 24
    assert {"raise", "coast", "turn", "fall"} <= seen
    assert ev == ("landed",)


def test_head_on_contact_is_a_crash_not_a_landing():
    from ships import Ship
    planet = Planet(psi0=0.0)
    px, pz = planet.pos(0.0)                         # (0, 22), moving toward +x
    pvx, pvz = planet.vel(0.0)
    s = Ship(px + 5.0, pz, -pvx, -pvz)               # just ahead, flying straight back at it
    s.fuel = 0.0
    assert _fly(s, planet, 400.0) == "crashed"


# ------------------------------------------------------------------- fluid
def test_quiet_disk_stays_healthy_for_a_long_time():
    f = Fluid(np.random.default_rng(0))
    for k in range(2500):
        f.step(28 / 24, planet_xz=(22 * math.sin(k * 0.01), 22 * math.cos(k * 0.01)))
    rel = f.rho / f.rho0
    assert np.isfinite(rel).all()
    # No pile-ups. (Inside the ISCO rho0 is just a floor and infalling gas is real,
    # so the ratio means nothing there.)
    assert rel[f.r1 > 6.6].max() < 6.0
    assert np.abs(f.u).max() < 0.1 and np.abs(f.w).max() < 0.1
    disk = (f.r1 > 7) & (f.r1 < 14)
    assert 0.1 < rel[disk].std() < 0.8      # structured, not flat and not shredded


def test_epicycles_oscillate_at_kappa():
    """A radial kick in a rotating disk oscillates at the epicyclic frequency kappa,
    not the orbital one. The kick is uniform in r (wavenumber ~ 0): a narrow kick
    would be a density wave instead, with omega^2 = kappa^2 + c_s^2 k^2."""
    f = Fluid(np.random.default_rng(1))
    f.STIR = 0.0
    f.DAMP = 1e9
    f.rho = np.broadcast_to(f.rho0, f.rho.shape).astype(np.float32).copy()
    i = int(np.argmin(abs(f.r1 - 11.0)))
    f.u[:] = np.where(f.r1[:, None] > 7.0, 0.004, 0.0)
    trace = []
    h = 0.5
    for _ in range(800):
        f.step(h)
        trace.append(float(f.u[i].mean()))
    trace = np.array(trace)
    # Use the first half-cycle: later on, neighbouring rings (each with its own kappa)
    # drift out of phase and the ring average fades.
    down = np.nonzero((trace[:-1] > 0) & (trace[1:] <= 0))[0][0]
    up = down + np.nonzero((trace[down:-1] < 0) & (trace[down + 1:] >= 0))[0][0]
    period = 2 * (up - down) * h
    kappa = math.sqrt(2 * f.om[i, 0] * f.kfac[i, 0])
    assert 2 * math.pi / period == pytest.approx(kappa, rel=0.05)


def test_puff_spreads_and_moves():
    f = Fluid(np.random.default_rng(2))
    f.STIR = 0.0
    f.rho = np.broadcast_to(f.rho0, f.rho.shape).astype(np.float32).copy()
    r = 18.0
    vc = float(v_circ(r)) * 0.85
    f.deposit(0.0, r, vc, 0.0, amount=3.0, heat=0.55)
    extra0 = f.rho - f.rho0
    def spread(extra):
        w = np.clip(extra, 0, None)
        return np.count_nonzero(w > 0.1 * w.max())
    s0 = spread(extra0)
    for _ in range(150):
        f.step(28 / 24)
    extra1 = f.rho - f.rho0
    assert spread(extra1) > 1.5 * s0        # pressure and shear spread it out
    assert extra1.max() < extra0.max()      # and it thins as it spreads


# ------------------------------------------------------------------- ships
def fly(r0, psi_off, vscale, T=6000):
    planet = Planet(psi0=0.0)
    p0 = planet.psi(0) + psi_off
    x, z = r0 * math.sin(p0), r0 * math.cos(p0)
    v = vscale * float(v_circ(r0))
    s = Ship(x, z, v * z / r0, -v * x / r0)
    t = 0.0
    while t < T:
        ev = s.step(25 / 30, t, planet)
        t += 25 / 30
        if ev:
            return ev[0]
    return "timeout"


def test_gentle_far_drop_reaches_the_planet():
    assert fly(30, 0.5, 1.0) == "landed"


def test_deep_slow_drop_is_torn_apart():
    assert fly(8, 0.0, 0.0) == "torn"


def test_ship_too_slow_at_r10_cannot_climb_out():
    assert fly(10, 1.0, 0.6) == "torn"


# ------------------------------------------------------------------ render
@pytest.mark.parametrize("cols,rows", [(20, 8), (80, 24), (140, 44), (300, 80)])
def test_render_any_size(lens, cols, rows):
    view = View(lens, cols, rows)
    scene = Scene(seed=1, persist=False)
    scene.drop_ship(25.0, 0.0, 0.0, -0.2)
    scene.puff_gas(-15.0, 5.0)
    for _ in range(40):
        scene.update(1 / 24)
    chars, color = Renderer().render(view, scene)
    assert chars.shape == (rows, cols)
    assert np.isfinite(color).all()
    assert (chars != " ").sum() > 0


@pytest.mark.parametrize("cols,rows", [(80, 24), (300, 80)])
def test_zoomed_all_the_way_out_stays_inside_the_lens_table(lens, cols, rows):
    from horizon import ZOOM_MIN
    view = View(lens, cols, rows, zoom=ZOOM_MIN)
    assert view.b.max() < lens.b[-1]
    scene = Scene(seed=1, persist=False)
    chars, color = Renderer().render(view, scene)
    assert np.isfinite(color).all() and (chars != " ").sum() > 0


def test_click_drops_ship_exactly_under_the_cursor(lens):
    """A point placed through a cell must appear, lensed, in that same cell."""
    v = View(lens, 140, 44)
    idx = np.nonzero(v.cross[0]["ok"] & (v.cross[0]["r"] < 44))[0]
    P = np.array([v.plane_point(i % v.cols, i // v.cols) for i in idx])
    c, r, vis, _ = v.lensed(P)[0]
    assert vis.all()
    assert (np.round(c) == idx % v.cols).all()
    assert (np.round(r) == idx // v.cols).all()


@pytest.mark.parametrize("mode", ["braille", "ascii"])
def test_jump_streak_ends_on_the_ship(lens, mode):
    """The streak's head and the arriving ship use the same lens, so they coincide."""
    v = View(lens, 140, 44)
    scene = Scene(seed=4, persist=False)
    x, z = 9.0, -4.0                       # close in, where lensing is strong
    scene.drop_ship(x, z, 0.1, 0.25)
    for _ in range(10):                    # ~0.42 s: streak still ~6.5 M long
        scene.update(1 / 24)
    rend = Renderer()
    rend.mode = mode
    rend.render(v, scene)
    (c, r, ok, _), _ = v.lensed(np.array([[x, 0.0, z]]))
    assert ok[0]
    ci, ri = int(round(c[0])), int(round(r[0]))
    near = {(a, b) for a in range(ci - 2, ci + 3) for b in range(ri - 1, ri + 2)}
    assert rend.drawn["streak"] & near


@pytest.mark.parametrize("mode", ["braille", "ascii"])
def test_planet_hides_a_ship_behind_it(lens, mode):
    """Depth test: a ship directly behind the planet (as seen from the camera) is not drawn."""
    v = View(lens, 140, 44)

    def ship_drawn(r_ship):
        scene = Scene(seed=3, persist=False)
        th = scene.theta_cam
        scene.planet.psi0 = th - scene.planet.om * scene.t      # planet between camera and hole
        px, pz = scene.planet.pos(scene.t)
        k = r_ship / scene.planet.r
        s = Ship(px * k, pz * k, 0.0, 0.0)
        scene.ships = [s]
        rend = Renderer()
        rend.mode = mode
        rend.render(v, scene)
        # Only the planet's patch of sky: the ship's secondary image (light that went
        # over the top of the hole) never passes the planet and stays visible.
        pc, pr, _, _ = v.lensed(rot_y(np.array([[px, 0.0, pz]]), -th), secondary=False)[0]
        c0, r0 = int(round(pc[0])), int(round(pr[0]))
        return any(abs(c - c0) <= 10 and abs(r - r0) <= 4 for c, r in rend.drawn["ship"])

    # The planet sits between the camera and the hole, at r = 22 on the camera's side.
    assert ship_drawn(18.0) is False     # closer to the hole: behind the planet, hidden
    assert ship_drawn(26.0) is True      # closer to the camera: in front of it


def test_ship_behind_the_limb_is_cut_dot_by_dot(lens):
    """A ship half behind the planet's edge keeps only the dots clear of the disc."""
    from render import _ship_dots
    v = View(lens, 140, 44)
    scene = Scene(seed=3, persist=False)
    th = scene.theta_cam
    scene.planet.psi0 = th - scene.planet.om * scene.t
    px, pz = scene.planet.pos(scene.t)
    # Just behind the planet (toward the hole) and sideways by about its radius.
    ux, uz = px / scene.planet.r, pz / scene.planet.r
    sx, sz = px * 0.8 + uz * 2.0, pz * 0.8 - ux * 2.0
    scene.ships = [Ship(sx, sz, 0.0, 0.0)]
    rend = Renderer()
    rend.render(v, scene)
    (c, r, ok, _), _ = v.lensed(rot_y(np.array([[sx, 0.0, sz]]), -th))
    assert ok[0]
    full = len(_ship_dots((c[0] + 0.5) * 2, (r[0] + 0.5) * 4, 0.0, 0.9)[0])
    drawn = rend.drawn["ship"]
    assert drawn                                        # some of it shows...
    assert rend.pdot is not None                        # the planet is on screen
    pd = rend.pdot.reshape(-1, 8)
    covered = {(i % v.cols, i // v.cols) for i in np.nonzero(np.isfinite(pd).all(axis=1))[0]}
    assert not (drawn & covered)                        # ...but none over the solid disc
    assert full > 0


def test_planet_is_drawn_in_braille(lens):
    """Fine frames trace the planet per dot: a round limb, not a block of ramp glyphs."""
    scene = Scene(seed=2, persist=False)
    scene.planet.psi0 = scene.theta_cam + 1.9 - scene.planet.om * scene.t
    view = View(lens, 140, 44)
    rend = Renderer()
    chars, color = rend.render(view, scene)
    assert rend.pdot is not None                        # the planet is on screen
    hit = np.isfinite(rend.pdot).reshape(view.rows, view.cols, 8)
    cells = hit.any(axis=2)
    assert cells.sum() > 20
    glyphs = chars[cells]
    assert all(0x2800 <= ord(g) <= 0x28FF or g == " " for g in glyphs)
    # Partly covered cells along the limb: the silhouette is finer than a cell.
    assert (hit.any(axis=2) & ~hit.all(axis=2)).sum() > 8


def test_planet_lights_render_on_night_side(lens):
    scene = Scene(seed=2, persist=False)
    scene.planet.lights = {(a, b) for a in range(10) for b in range(24)}
    # Put the planet in front of the hole so we see its night side.
    scene.planet.psi0 = -scene.planet.om * scene.t
    view = View(lens, 140, 44)
    chars, color = Renderer().render(view, scene)
    warm = (color[..., 0] > 200) & (color[..., 2] < 140) & (chars != " ")
    assert warm.any()


def test_ship_thrusts_only_along_its_nose():
    """Thrust is applied along the attitude, and a ship facing the wrong way turns at a
    finite rate before it can burn."""
    import ships as ships_mod
    planet = Planet(psi0=0.0)
    r0 = 12.0
    v = 0.5 * float(v_circ(r0))                  # too slow: it will want to thrust
    s = Ship(0.0, r0, v, 0.0)
    s.mode = "climb"
    want = None
    for _ in range(400):
        s.step(0.2, 0.0, planet)
        a = math.hypot(s.ax, s.az)
        if a > 1e-6:
            # along the nose: the applied thrust is parallel to (cos att, sin att)
            assert abs(s.ax * math.sin(s.att) - s.az * math.cos(s.att)) < 1e-9
            assert s.ax * math.cos(s.att) + s.az * math.sin(s.att) > 0
            want = math.atan2(s.az, s.ax)
    assert want is not None
    # Point it backwards and step once: no burn yet, and the turn is rate-limited.
    s.att = want + math.pi
    before = s.att
    s.step(0.2, 0.0, planet)
    turned = abs((s.att - before + math.pi) % (2 * math.pi) - math.pi)
    assert turned <= ships_mod.SLEW * 0.2 + 1e-9
    assert math.hypot(s.ax, s.az) < 1e-9


def test_landings_light_up_land():
    from world import terrain
    p = Planet()
    for lb in range(p.LAT_BINS):
        for ob in range(0, p.LON_BINS, 3):
            a, b = p.nearest_land_bin(lb, ob)
            assert terrain(p.bin_normal(a, b)) > 0


def test_overlay_keeps_the_gas_around_it():
    """A ship over gas keeps the gas dots beyond a one-dot halo, not a cell-sized hole."""
    from render import _Dots, _ship_dots
    rows, cols = 12, 30
    chars = np.full((rows, cols), chr(0x28FF))          # every dot lit
    color = np.full((rows, cols, 3), 200.0)
    d = _Dots(rows, cols, None, 0.0)
    X, Y, part = _ship_dots(30.0, 24.0, 0.0, 0.9)
    d.add(X, Y, np.array([255.0, 255.0, 255.0]), 3)
    d.paint(chars, color)
    lit = sum(bin(ord(g) - 0x2800).count("1") for g in chars.reshape(-1))
    cells = len(set(zip((X // 2).tolist(), (Y // 4).tolist())))
    lost = rows * cols * 8 - lit
    assert 0 < lost < cells * 8 - len(X)                # some halo, far from whole cells
    assert np.isfinite(color).all()


# ------------------------------------------------------------------- input
def test_parse_sgr_mouse_and_keys():
    evs, rest = parse("q\x1b[<0;10;5M\x1b[<32;12;6M\x1b[<0;12;6m\x1b[<2;3;4M\x1b[A")
    assert rest == ""
    assert evs == [
        ("key", "q"),
        ("mouse", 0, 9, 4, "press"),
        ("mouse", 0, 11, 5, "drag"),
        ("mouse", 0, 11, 5, "release"),
        ("mouse", 2, 2, 3, "press"),
        ("key", "up"),
    ]


def test_crash_ploughs_up_gas():
    """A ship that hits the planet too fast throws up hot gas, more the faster it hits,
    and none of it is left inside the planet."""
    def crash(rel):
        scene = Scene(seed=4, persist=False)
        pl = scene.planet
        px, pz = pl.pos(scene.t)
        pvx, pvz = pl.vel(scene.t)
        # Strike the leading face at a slant: rel along -x, offset to the side.
        s = Ship(px + pl.radius * 0.8, pz + pl.radius * 0.6, pvx - rel, pvz)
        m0 = scene.fluid.total_mass
        rho0 = scene.fluid.rho.copy()
        scene._plow(s)
        f = scene.fluid
        added = f.rho - rho0
        inside = (f.X - px) ** 2 + (f.Z - pz) ** 2 < (pl.radius * 0.5) ** 2
        assert added[inside].max() < 0.05 * added.max()
        assert scene.lost == 1
        return f.total_mass - m0

    slow, fast = crash(0.15), crash(0.4)
    assert 0 < slow < fast


def test_crash_debris_keeps_the_ships_momentum():
    """Seen from the planet, the gas a crash throws up moves on the way the ship was
    going, not just straight up off the surface."""
    def momentum(f):
        cell = f.r * f.r * np.log(f.r1[1] / f.r1[0]) * f.dpsi
        vt = f.vK + f.w
        vx = f.u * f.sin + vt * f.cos
        vz = f.u * f.cos - vt * f.sin
        m = f.rho * cell
        return float(m.sum()), float((m * vx).sum()), float((m * vz).sum())

    scene = Scene(seed=4, persist=False)
    pl = scene.planet
    px, pz = pl.pos(scene.t)
    pvx, pvz = pl.vel(scene.t)
    # A glancing hit at the point n = (0.8, 0.6) on the surface: sliding along the
    # tangent t = (-0.6, 0.8) at 0.35, only 0.1 into the ground.
    n, t = (0.8, 0.6), (-0.6, 0.8)
    rel = (0.35 * t[0] - 0.1 * n[0], 0.35 * t[1] - 0.1 * n[1])
    s = Ship(px + pl.radius * n[0], pz + pl.radius * n[1], pvx + rel[0], pvz + rel[1])
    m0, px0, pz0 = momentum(scene.fluid)
    scene._plow(s)
    m1, px1, pz1 = momentum(scene.fluid)
    dm = m1 - m0
    # Momentum the crash added, in the planet's frame, along the ship's slide.
    dpx, dpz = (px1 - px0) - dm * pvx, (pz1 - pz0) - dm * pvz
    along = dpx * t[0] + dpz * t[1]
    assert along > 0.3 * 0.35 * dm


def _two_ships(rel_speed, gap=3.0):
    """Two ships on the same orbit-ish path, closing head-on at rel_speed, gap apart."""
    scene = Scene(seed=5, persist=False)
    scene.planet.psi0 = math.pi            # well away
    x, z = 0.0, 30.0
    vc = float(v_circ(30.0))
    a = Ship(x - gap / 2, z, vc + rel_speed / 2, 0.0)
    b = Ship(x + gap / 2, z, vc - rel_speed / 2, 0.0)
    a.fuel = b.fuel = 0.0                  # no burns: pure coasting
    scene.ships = [a, b]
    return scene


def test_ships_smash_into_each_other():
    scene = _two_ships(0.5)
    m0 = scene.fluid.total_mass
    for _ in range(24):
        scene.update(1 / 24)
        if not scene.ships:
            break
    assert scene.ships == [] and scene.lost == 2
    assert scene.fluid.total_mass > m0


def test_fast_ships_do_not_pass_through_each_other():
    """1.4 M apart closing at 1.0c, over one long frame (0.1 s = 2.8 M): they end
    1.4 M apart the other way round, out of contact at both ends of the frame. Only
    the swept test sees that they met in between."""
    scene = _two_ships(1.0, gap=1.4)
    scene.update(0.1)
    assert scene.ships == [] and scene.lost == 2


def test_gentle_touch_bounces():
    scene = _two_ships(0.04)
    a, b = scene.ships
    for _ in range(4 * 24):
        scene.update(1 / 24)
    assert len(scene.ships) == 2 and scene.lost == 0
    # They separated: a now moves slower along x than b (relative to the start).
    assert a.vx - b.vx < 0


def test_holding_right_click_pours_gas():
    """Press starts the stream, drags move it, release stops it; a still, held button
    keeps pouring every frame even though the terminal sends nothing."""
    import argparse
    from horizon import App
    app = App(argparse.Namespace(seed=1, fresh=True, demo=False))
    app.rebuild(80, 24)
    m0 = app.scene.fluid.total_mass
    app.handle(("mouse", 2, 30, 16, "press"))
    m1 = app.scene.fluid.total_mass
    assert m1 > m0 and app.pour == (30, 16)
    puff = m1 - m0
    for _ in range(24):                          # one second held still
        app.pour_step(1 / 24)
    m2 = app.scene.fluid.total_mass
    for _ in range(24):                          # and another
        app.pour_step(1 / 24)
    m3 = app.scene.fluid.total_mass
    assert m3 - m2 == pytest.approx(m2 - m1, rel=0.01)       # a steady flow
    assert 0.5 * puff < m2 - m1 < 3 * puff                   # a puff or two a second
    m2 = m3
    app.handle(("mouse", 2, 34, 17, "drag"))
    assert app.pour == (34, 17)
    app.handle(("mouse", 2, 34, 17, "release"))
    assert app.pour is None
    app.pour_step(1 / 24)
    assert app.scene.fluid.total_mass == pytest.approx(m2, rel=1e-6)


def test_parse_keeps_partial_sequence():
    evs, rest = parse("x\x1b[<0;1")
    assert evs == [("key", "x")]
    assert rest == "\x1b[<0;1"
    evs, rest = parse(rest + "0;5M")
    assert evs == [("mouse", 0, 9, 4, "press")]


def test_parse_lone_escape_and_wheel():
    assert parse("\x1b")[0] == [("key", "esc")]
    assert parse("\x1b[<64;5;5M")[0] == [("mouse", 0, 4, 4, "wheel")]


def test_painter_turns_cells_into_pixels():
    """Recording and previews paint cells with the terminal font: a braille cell
    lights pixels in its own colour, a blank cell stays background."""
    pytest.importorskip("PIL")
    from tools.frames import BACKGROUND, Painter
    try:
        p = Painter(12)
    except SystemExit:
        pytest.skip("no monospace font on this machine")
    chars = np.array([["\u28ff", " "]])
    color = np.array([[[250.0, 120.0, 30.0], [255.0, 255.0, 255.0]]])
    px = p.paint(chars, color)
    assert px.shape == (p.ch, 2 * p.cw, 3) and px.dtype == np.uint8
    full, blank = px[:, :p.cw].reshape(-1, 3), px[:, p.cw:].reshape(-1, 3)
    assert (blank == BACKGROUND).all()
    lit = full[full[:, 0] > 200]
    assert len(lit) > 0 and (lit[:, 2] < 60).all()       # orange, not white


def test_clearing_city_lights_takes_two_presses(monkeypatch, tmp_path):
    """One c only asks; a second c within the window clears the lights and the
    landed / lost counts, and saves that at once."""
    import argparse
    import sim
    from horizon import App
    monkeypatch.setattr(sim, "LIGHTS_FILE", tmp_path / "lights.json")
    app = App(argparse.Namespace(seed=1, fresh=False, demo=False))
    sc = app.scene
    sc.planet.lights = {(3, 4), (5, 6)}
    sc.landed, sc.lost = 7, 3
    app.handle(("key", "c"))
    assert sc.planet.lights and sc.landed == 7            # first press only asks
    app.clear_armed -= 10.0                               # the window lapses
    app.handle(("key", "c"))
    assert sc.planet.lights                               # that one only re-armed
    app.handle(("key", "c"))
    assert sc.planet.lights == set() and sc.landed == 0 and sc.lost == 0
    saved = sim.json.loads((tmp_path / "lights.json").read_text())
    assert saved == {"lights": [], "landed": 0, "lost": 0}
