# The math behind horizon

Every equation the code uses, derived from the Schwarzschild metric. Units are
G = c = M = 1 throughout, so the horizon is at r = 2, the photon sphere at
r = 3 and the innermost stable circular orbit (ISCO) at r = 6.

## 1. Conserved quantities

The Schwarzschild metric, in the equatorial plane (theta = pi/2):

```
ds^2 = -(1 - 2M/r) dt^2 + dr^2 / (1 - 2M/r) + r^2 dphi^2
```

It does not depend on t or phi, so two quantities are conserved along any
geodesic (dot = derivative with respect to the affine parameter lambda; for
massive particles lambda is proper time tau):

```
E = (1 - 2M/r) t_dot          energy per unit mass
L = r^2 phi_dot               angular momentum per unit mass  (call it h)
```

The normalization of the 4-velocity gives the third equation:

```
-(1 - 2M/r) t_dot^2 + r_dot^2 / (1 - 2M/r) + r^2 phi_dot^2 = -k
```

with k = 1 for massive particles and k = 0 for light. Substitute t_dot and
phi_dot from the conserved quantities and multiply through by (1 - 2M/r):

```
r_dot^2 = E^2 - (1 - 2M/r) (k + h^2 / r^2)                              (1)
```

## 2. The orbit equation (Binet form)

Switch from r(lambda) to u(phi) with u = 1/r. Using phi_dot = h u^2:

```
r_dot = dr/dphi * phi_dot = (-1/u^2 du/dphi) (h u^2) = -h du/dphi
```

So (1) becomes, with u' = du/dphi:

```
h^2 u'^2 = E^2 - (1 - 2Mu) (k + h^2 u^2)
```

Divide by h^2 and expand:

```
u'^2 = E^2/h^2 - k/h^2 + 2Mk u/h^2 - u^2 + 2M u^3                      (2)
```

Differentiate with respect to phi and divide by 2u' (valid away from turning
points, and the result holds there by continuity):

```
u'' + u = M k / h^2 + 3 M u^2                                           (3)
```

That is the whole of GR's orbit modification: the term 3Mu^2. Drop it and (3)
is Newton's conic-section equation.

- **Matter (k = 1):** `u'' + u = M/h^2 + 3Mu^2`
- **Light (k = 0):** `u'' + u = 3Mu^2`. Light has no rest mass, so the 1/h^2
  term vanishes, and the path depends only on the ratio b = h/E, the impact
  parameter. With M = 1 this is the `3u^2 - u` in `lens.py`.

## 3. Light: first integral and the shadow

For k = 0, equation (2) is:

```
u'^2 = 1/b^2 - u^2 + 2 u^3                                              (4)
```

`lens.py` uses this to start each ray: at the camera, u = 1/r_cam, and u' is the
positive root (the ray heads inward). It also uses (4) for the ray tangent when
it hits the planet.

**The shadow edge.** A photon can circle the hole where u' = 0 and u'' = 0 at the
same time. From (3) with u'' = 0: u = 3u^2, so u = 1/3 (r = 3, the photon sphere).
Put that into (4) with u' = 0:

```
1/b^2 = u^2 - 2u^3 = 1/9 - 2/27 = 1/27      =>   b_crit = sqrt(27) = 3 sqrt(3) ~ 5.196
```

Rays with b < b_crit fall in. That is the edge of the black disk you see, and the
test suite checks the table puts it exactly there.

**The table.** Every ray starts at the same r_cam, so its path u(phi) depends
only on b. `LensTable` integrates (3) once with RK4 for 3600 values of b from 0.02
to 90 (spacing 0.025) and stores u on a phi grid, plus three angles per ray: where
it is captured (u reaches 1/2), where it escapes (u returns to 0), and its
periapsis (u' = 0).

Why 90: a ray aimed at screen offset x (measured at the hole's distance) makes an
angle alpha with the line to the hole, tan(alpha) = x / r_cam, and its impact
parameter is

```
b = r_cam sin(alpha) = x / sqrt(1 + (x / r_cam)^2)
```

Fully zoomed out (zoom 0.25) the screen corners sit at x ~ 117, so b ~ 84.

## 4. Rays in 3D: one plane per screen cell

A ray stays in the plane spanned by the camera position C and its direction d.
Build an orthonormal basis for that plane:

```
e1 = C / |C|
e2 = normalize(d - (d . e1) e1)
b  = |C x d|                     (impact parameter, since |d| = 1)
```

A point at polar angle phi along the ray is `r(phi) (cos phi e1 + sin phi e2)`.

**Disk crossings.** The disk is the plane y = 0. The ray's height is proportional
to `e1y cos phi + e2y sin phi = A cos(phi - delta)` with `delta = atan2(e2y, e1y)`.
It is zero at:

```
phi_k = delta + pi/2 + k pi,     k = 0, 1, 2
```

k = 0 is the direct image of the disk, k = 1 is the far side lensed up over the
top (and the underside lensed below), k = 2 is the thin photon-ring image. The
camera never moves relative to the hole, so all of this is computed once per
screen size, tilt and zoom.

**Running the lens backwards.** For an object at point Q, build the plane through
C, the hole and Q, find Q's angle phi_q in it, and solve u(b, phi_q) = 1/|Q| for b
from the table. The largest b that works is the least-bent ray: the primary image.
The ray going round the other side (e2 flipped, angle 2 pi - phi_q) gives the
secondary image. Stars at infinity work the same way, with the escape angle
phi_inf(b) inverted instead of u.

## 5. Matter: one force that reproduces GR orbits

For a Newtonian central force f(r) per unit mass (positive outward), Binet's
equation is:

```
u'' + u = -f(1/u) / (h^2 u^2)
```

Ask which f makes this match the GR equation u'' + u = M/h^2 + 3Mu^2:

```
-f / (h^2 u^2) = M/h^2 + 3M u^2
f = -(M u^2 + 3 M h^2 u^4) = -(M/r^2 + 3 M h^2 / r^4)
```

So integrating

```
a = -(M/r^2 + 3 M h^2 / r^4) r_hat,       h = |r x v|
```

in ordinary Cartesian coordinates traces exact Schwarzschild orbit shapes, with
time standing in for the particle's proper time. Because it is just a force, ship
thrust and gas viscosity can simply be added to it. The test suite integrates
both this force and equation (3) directly, and checks that they agree on the
periapsis advance of a strong-field orbit (about 2.08 rad per orbit).

## 6. Circular orbits and the ISCO

**Speed.** On a circular orbit, h = r v, and the force supplies the centripetal
acceleration:

```
v^2 / r = M/r^2 + 3M (r v)^2 / r^4
v^2 (1/r - 3M/r^2) = M/r^2
v_c^2 = M / (r - 3M)
```

This diverges at r = 3M: only light can circle there.

**Stability.** Perturb a circular orbit: u = u0 + eps. Linearize (3):

```
eps'' + eps = 6 M u0 eps      =>     eps'' + (1 - 6 M u0) eps = 0
```

The orbit is stable (eps oscillates) only if 1 - 6Mu0 > 0, i.e. r > 6M. Inside
the ISCO a ship can still hold a circular orbit, but only by thrusting
continuously against an instability. That is where ships visibly struggle.

## 7. Doppler and gravitational shift of the disk

Gas on a circular orbit has 4-velocity `u = u^t (1, 0, 0, Omega)` with the
coordinate angular speed `Omega = sqrt(M/r^3)` and:

```
u^t = 1 / sqrt(1 - 3M/r)
```

(from the normalization with phi_dot = Omega t_dot). A photon has conserved
E = -p_t and L = p_phi. The energy the gas emits it at is `-p . u = u^t (E - Omega L)`,
and a distant observer receives E, so the frequency ratio is:

```
g = nu_obs / nu_emit = sqrt(1 - 3M/r) / (1 - Omega L/E)
```

L/E is the photon's angular momentum about the disk axis, the same everywhere
along the ray, so it is computed at the camera from the ray direction:
`L_y = -(C x d)_y` (the photon travels along -d). Gas moving toward you has
Omega L > 0, the denominator shrinks and g > 1.

Observed brightness scales as g^4 bolometrically. The code uses g^3, the
specific-intensity scaling (I_nu / nu^3 is invariant). With g^4 the receding side
of the disk all but vanishes in ten glyph levels. Observed temperature is
g times the local temperature `T(r) ~ r^-3/4`, which picks the color.

Inside the ISCO the gas is plunging, not orbiting, so the code uses the static
redshift `sqrt(1 - 2M/r)` there.

## 8. The disk as a fluid

The gas is a 2D fluid on the polar grid the renderer already samples: 160 rings
log-spaced from r = 2 to 48, 384 cells round each. Per cell: surface density rho,
temperature T, radial velocity u, and w, the azimuthal velocity *relative to a
circular orbit*:

```
v_psi = v_K(r) + w        v_K^2 = 1/(r - 3)   (section 6)
```

### 8.1 Equations of motion in the orbit's frame

Radial momentum, with g(r) the effective gravity of section 5 and P the pressure:

```
du/dt = v_psi^2 / r - g(r) - (1/rho) dP/dr
```

A circular orbit is exactly the balance `v_K^2 / r = g(r)`, so subtract it:

```
v_psi^2/r - g = (v_K + w)^2/r - v_K^2/r = (2 v_K w + w^2) / r
```

Azimuthal momentum (the `u v_psi / r` term is the Coriolis-like part of polar
coordinates):

```
dv_psi/dt + u v_psi / r = -(1/(rho r)) dP/dpsi
```

Following a parcel, `dv_psi/dt = dw/dt + u dv_K/dr`, so

```
dw/dt = -u (dv_K/dr + v_K/r) - u w / r - (1/(rho r)) dP/dpsi
      = -u (1/r) d(r v_K)/dr - u w / r - ...
```

### 8.2 Epicycles, and why the ISCO is special

Drop pressure and the small `w^2`, `u w` terms. With `v_K / r = Omega`:

```
du/dt =  2 Omega w
dw/dt = -u kappa^2 / (2 Omega)     where  kappa^2 = (2 Omega / r) d(r v_K)/dr

d^2u/dt^2 = 2 Omega dw/dt = -kappa^2 u
```

A nudged parcel oscillates at the epicyclic frequency kappa. For this potential:

```
r v_K = r / sqrt(r - 3)
d(r v_K)/dr = (sqrt(r-3) - r / (2 sqrt(r-3))) / (r - 3) = (r - 6) / (2 (r-3)^1.5)

kappa^2 = 2 (1 / (r sqrt(r-3))) (r - 6) / (2 r (r-3)^1.5) = (r - 6) / (r^2 (r-3)^2)
Omega^2 = 1 / (r^2 (r - 3))

kappa^2 / Omega^2 = (r - 6) / (r - 3)
```

(Newtonian gravity has kappa = Omega.) kappa^2 falls to zero at r = 6 and is
negative inside: a nudged parcel no longer swings back, it runs away. That is the
ISCO again, seen from the fluid's side. The code computes `kappa^2/(2 Omega)` as
`(1/r) d(r v_K)/dr` numerically, and `tests/` checks that a radial kick at r = 11
rings at the analytic kappa (0.0254, versus Omega = 0.0325).

Inside the ISCO the gas gets no forces at all: it keeps the angular momentum it
had at r = 6, `L = 6 v_K(6) = 6/sqrt(3)`, so `Omega = L / r^2`, and it falls. The
infall speed ramps up across the disk's inner edge (r = 6.6 to 6) instead of
starting from zero at r = 6. Otherwise the slow inward drift piles gas into the
last stable ring, because constant mass flux `rho U r` through a tiny U forces a
huge rho.

### 8.3 Pressure

Isothermal-ish: `P = c_s^2 rho` with `c_s = (H/R) v_K sqrt(T / T0)` and
`H/R = 0.07`, a thin disk. Then `(1/rho) grad P = c_s^2 grad(ln rho)`. The quiet
disk rho0(r) is taken to be in equilibrium (its own pressure gradient only shifts
the orbital speed by about (H/R)^2, half a percent), so the force uses
departures from it: `c_s^2 grad ln(rho / rho0)`. Hot gas pushes harder, so a
fresh hot spot shoves its surroundings aside.

Adding pressure to the epicycle gives sound waves riding on it: a ripple of
radial wavenumber k oscillates at

```
omega^2 = kappa^2 + c_s^2 k^2
```

These are the density waves that run through the disk after a puff lands.

### 8.4 Transport: let the orbit do the moving

Orbital speed in the inner disk is about 0.4c. Moving that with an ordinary
advection scheme smears everything into rings within a few turns. Instead, each
step first shifts every ring along psi by exactly `Omega(r) h` (the FARGO trick),
using the Fourier shift theorem:

```
f(psi - Omega h)   <->   F_k exp(-i k Omega h)
```

That shift costs no numerical diffusion however far it moves. Only the small
residual flow (u, w) is advected numerically (first-order upwind). The
differential part of the shift (inner rings turn faster) is what shears clumps
into trailing spirals.

### 8.5 Continuity and heat

Mass: `d rho/dt + div(rho v) = 0`, so following the flow
`D rho / Dt = -rho div v`. The orbital shift is a pure rotation of each ring
(zero divergence), so only the residual flow counts:

```
rho_new = upwind(rho) (1 - h div)
```

Heat: adiabatic gas has `T ~ rho^(gamma - 1)`, so

```
D ln T / Dt = (gamma - 1) D ln rho / Dt = -(gamma - 1) div v      gamma = 5/3
```

Squeezed gas heats and expanding gas cools. T also relaxes back to the thin-disk
temperature `T0 = (6/r)^(3/4)` over 120 M (cooling).

### 8.6 What keeps it alive

- **Stir.** Real disks are turbulent (the magnetorotational instability). Here a
  bank of smooth random fields, rotated and re-drawn each step, kicks u and w by
  about 2% of the sound speed, only where the disk is dense. Each field has zero
  mean on every ring: the orbital shift can't change a ring's average, so any
  leftover mean would push that whole ring the same way every step.
- **Drift and refill.** Gas creeps inward at 0.002 c (standing in for viscous
  accretion) and the disk slowly refills toward rho0 (time scale 2500 M), so it
  neither drains nor overflows.
- **Damping and smoothing.** Velocity departures decay over 500 M. A light
  neighbour average removes the grid-scale checkerboard that central differences
  leave undamped. Density and temperature are smoothed as departures from rho0
  and T0, so the smoothing can't erode the disk's steep inner edge.
- **Edges.** The innermost ring is held at rho0 (the horizon swallows whatever
  arrives), and the outer 20% of the grid is a sponge relaxing to the quiet state,
  so nothing reflects off r = 48.
- **The planet** pulls on the gas with a softened point mass (2.5e-4, softening
  1.5) and raises faint spiral wakes in the outer gas.

### 8.7 Emission

```
emission = rho T^4 EMIS
```

For the quiet disk, `T0^4 = (6/r)^3` and `rho0 ~ (1 - sqrt(6/r))`, so this is
the thin-disk shape `(6/r)^3 (1 - sqrt(6/r))`. With `s = sqrt(6/r)` it is
`s^6 (1 - s)`, which peaks at `s = 6/7` (r ~ 8.17). rho0 is normalized to 1 there
(`1 - sqrt(6/8.17) = 0.1427`) and `EMIS = (8.17/6)^3`, so the peak emits 1. The
renderer reads rho and T at every disk crossing, multiplies by g^3 (section 7),
and colors by the observed temperature T g. Opacity is
`1 - exp(-(2.4 emission + 0.06 rho))`.

What the user does maps onto the fluid directly:

| action | in the fluid |
|---|---|
| right-click puff | a blob of cool gas (T = 0.55) at 78 to 92% of orbital speed: it swings inward on an eccentric path, spreads under its own pressure, shears out |
| ship torn apart | a hot (T = 1.3) blob stretched 3.5x along the radius, carrying the ship's velocity |
| engine burn | a velocity kick to the gas behind the ship, opposite the thrust, plus a little heat |
| hot spot (ambient) | a small hot blob at orbital speed |
| flare (ambient) | a burst of heat at the inner edge, decaying over a few r |

## 9. Infall as seen from far away

A distant observer sees infalling matter slow down. Coordinate time and proper
time are related by `dtau/dt = (1 - 2M/r)/E`. The code applies the factor
`(1 - 2/r)/(1 - 2/6)` to a ship's time step inside the ISCO, so a doomed ship
crawls, reddens and dims as it approaches the horizon. Plunging gas uses the
static redshift of section 7.

## 10. Deliberate departures from reality

- **Tides.** A ship-sized object near a stellar-mass hole is shredded far outside
  the horizon, and near a supermassive one it crosses intact. Here ships tear at
  r < 4.2, where it reads best on screen.
- **Beaming** uses g^3 instead of g^4 (section 7).
- **The disk does not light the planet's night side.** The planet gets a little
  rim light so it stays readable against black space.
- **Jump streaks** are lensed point by point like everything else, so they bend
  round the hole and end exactly on the ship. Arriving from light speed is the one
  sci-fi leap. The streak is drawn as motion blur. The head travels the approach
  line, braking to rest at the drop point over T = 0.6 s:

  ```
  tau    = age / T
  s_head = -D (1 - tau)^3                 D = 90 M back along the arrival line
  speed  = 3 D (1 - tau)^2                -> 0 at the drop point
  tail   = s_head - 0.32 speed            streak length = speed x blur time
  ```

  So it streaks in long and thin from off screen, shrinks as it brakes, and closes
  to a point just as the ship appears. Brightness rises toward the head (deep blue
  to blue-white), a faint wake decays over ~6 M behind the tail, and it all fades
  out 0.35 s after arrival. Leaving runs the other way (s_head = D tau^3 over
  0.5 s) with a shorter blur of 0.1, so the tail lets go of the start point at
  tau = 0.3 (where D tau^3 = 0.1 x 3 D tau^2): the streak stretches out of the
  ship, then snaps loose and is gone.
- **The fluid** is 2D (vertically averaged), close to isothermal, first-order
  upwind, and kept alive by a random stir rather than real magnetic turbulence
  (section 8.6). It is built to look and react like a disk, not to predict one.

## 11. Ship guidance

Finite thrust (A_MAX = 0.0022) and a finite delta-v budget (0.55). No outcome is
scripted.

**Attitude.** The engine is fixed to the hull, so a ship can only push along its
nose. Guidance commands an acceleration vector a_cmd; the ship slews its nose angle
att toward it at a finite rate and burns with what lines up:

```
err  = wrap(angle(a_cmd) - att)
att += clamp(err, -SLEW dt, +SLEW dt)           SLEW = 0.08 rad / M
a    = |a_cmd| * max(cos(err'), 0)^2            err' = error after the slew
a_vec = a * (cos att, sin att)
```

A half turn takes pi / 0.08 = 39 M, about 1.4 s on screen. cos^2 means nothing
until within 90 degrees, half thrust at 45, full once lined up; a slightly
misaligned burn leaks a * sin(err') sideways, which the guidance loops correct.
Burns last hundreds of M, so the turns cost little: a landing scan (144 drops each
way) gives 136 prograde landings either way, and 99 to 103 retrograde with or
without the turns. The plume leaves straight out the back.

- **Climb.** Work in the radial/prograde frame. Command a tangential speed slightly
  above or below circular to spiral toward a target radius, and a small radial
  speed toward it:
  ```
  vt_des = v_c(r) (1 + 0.35 clamp((r_t - r)/r, -0.3, 0.3))
  vr_des = clamp(0.004 (r_t - r), -0.025, 0.025)
  a      = 0.03 (v_des - v)            then saturate at A_MAX
  ```
- **Phasing.** The target radius is the planet's, shifted by how far the planet
  leads: lower orbits are faster, so a ship behind drops a few radii to catch up.
  It always goes low unless the planet is only slightly behind. Climbing high and
  waiting costs a climb back out of the well, which is what drained the first
  version's tanks.
- **Close.** Within 7 M of the planet: a velocity loop on relative velocity, with
  differential-gravity feedforward so the loop only has to fight the error:
  ```
  a = 0.03 (V_planet + k d - v) + (g(planet) - g(ship))
  ```
- **Drift.** Out of propellant: a faint drag bleeds energy until the hole takes it.

### 11.1 The wrong way round

Gravity does not care which way a ship orbits, and ships keep the direction they
were dropped in. But the planet orbits prograde and landing means matching its
velocity, so a retrograde ship has to reverse its orbit. Reversing in place costs
2 v_c, plus gravity losses: mid-reversal the tangential speed passes through zero,
nothing holds the ship up, and the engine has to (it can only manage that beyond
`r = sqrt(1/A_MAX) ~ 21`). At r = 26 that is about 0.45 of a 0.55 budget.

The cheap way is the one real spacecraft use: reverse where the ship is nearly
still, at the top of a high ellipse. Vis-viva (Newtonian, mu = 1), from a circle at
r0 = 26 to an apoapsis of 58 and back down to the planet at 22:

```
raise:      v_p = sqrt(2 ra / (r0 (r0 + ra))) = sqrt(116 / (26 * 84)) = 0.2305
            dv1 = v_p - sqrt(1/r0) = 0.2305 - 0.1961                   = 0.034
turn:       v_a = v_p r0 / ra = 0.103 (backwards)
            v_a2 = sqrt(2 rp / (ra (ra + rp))) = sqrt(44 / (58 * 80))  = 0.097 (forwards)
            dv2 = v_a + v_a2                                            = 0.200
arrive:     v_p2 - v_c(22) = 0.097 * 58/22 - 0.213                     = 0.043
                                                                  total ~ 0.28
```

**Exact arcs.** Kepler's numbers are only a guide this close to the hole: orbits
precess, so periapsis to apoapsis is not pi, and the arcs run faster. The planner
works with this sim's own force instead. Both apsides of an orbit satisfy
`E = h^2/(2r^2) - 1/r - h^2/r^3` (the effective potential of section 5 with
`V = -1/r - h^2/r^3`); subtracting the two conditions gives

```
h^2 = (1/rp - 1/ra) / (1/(2 rp^2) - 1/rp^3 - 1/(2 ra^2) + 1/ra^3)
```

and the time and angle between apsides are

```
T     = integral rp..ra  dr / vr
sweep = integral rp..ra  (h / r^2) dr / vr,      vr = sqrt(2 (E - V_eff(r)))
```

With `r = m - d cos(eta)` (m, d the mean and half-difference of the apsides),
`dr = d sin(eta) d eta` cancels the square-root zeros of vr at both ends, so a plain
midpoint rule is accurate. Check: for a near-circular orbit the sweep comes out as
`pi / sqrt(1 - 6/r)`, the Schwarzschild apsidal angle (3.68 rad at r = 22).

**The plan.** Once circular (retrograde), the ship tries every apoapsis ra from 40
to 64 and return periapsis rp within 3 of the planet's orbit. The trip out sweeps
the angle backwards by sweep1, the trip back forwards by sweep2, so it arrives at
`theta0 - sweep1 + sweep2` after `T1 + T2`. ra moves that time over about 6 rad of
planet motion; rp fine-tunes it. It takes the affordable plan whose arrival point
the planet will be closest to. If none is affordable the ship is stranded: engines
off, circling the wrong way while the orbit slowly decays.

**Finite burns.** The plan treats burns as instantaneous. The turn burn lasts about
100 M, so it is centered on apoapsis (started when apoapsis is half a burn away),
which makes the finite burn act like the instant one to first order. Coasting near
apoapsis the ship knows its time to go from `vr / |a_r|`.

**Midcourse correction.** Centering is not perfect: mid-turn the ship has no
orbital speed and no centrifugal support, so it sags onto a slightly smaller orbit
and arrives early. On the way down it re-predicts, from its actual state, where the
planet will be when it reaches periapsis (same integrals, from r_now down to rp),
and fixes the angular momentum with a Newton step, slope by finite difference.
It never lowers periapsis below 15 to buy phase.

Contact with the planet faster than 0.08c relative to it is a crash, not a landing,
and the ship ploughs up the ground. At the impact point split the relative
velocity into the part along the outward surface normal n and the part along the
surface:

```
vn  = v_rel . n          (< 0: into the ground)
v_t = v_rel - vn n
e   = 0.6 |vn| n + 0.8 v_t,  normalised      the ejecta curtain's direction
```

The normal part rebounds and the tangential part carries on, so a glancing hit
sprays forward along the surface and a head-on hit splashes straight up. Four
clumps go out along e (each scattered by ~20 degrees, never back into the ground),
starting 0.5 out along n and then 0.8 to 2.2 further along e, at 0.35 to 0.65 of
the impact speed, plus the planet's own orbital velocity.

The ship's momentum carries on too. The ground absorbs most of the inward part
and the rest skims along:

```
m = 0.35 |vn| n + v_t,  normalised        the way the wreck keeps going
```

The wreck itself goes as two hot clumps downstream along m at about 0.8 of the
impact speed. Every curtain clump also gets 0.5 of the impact speed along m. And
the gas already there is shoved along m by 0.5 of the impact speed (fluid.push):
a deposit mixes its velocity with the local gas by mass, so in the disk the new
gas alone would hand on only a fraction of its momentum. A glancing hit leaves a
streak of hot debris running on past the impact; a head-on one has nothing to
carry (v_t ~ 0) and splashes back up. Excavated mass grows with the impact energy
per unit mass, 1/2 v_rel^2:

```
amount = clip(35 |v_rel|^2, 1.5, 7)      (a puff is 2.5; 0.2c gives 1.5, 0.45c the cap)
heat   = clip(0.8 + 2 |v_rel|, 0.9, 1.6)
```

The debris then shears out along the planet's orbit like any other gas.

**Ship on ship.** Ships touch at 0.9 M apart. Over one frame each moves in a near
straight line, so their separation is d(f) = d0 + f e, with e = d1 - d0 and f in
[0, 1]. The closest approach is at

```
f* = clip(-(d0 . e) / |e|^2, 0, 1)
```

and they met if |d(f*)| < 0.9, even when both ends of the frame are farther apart
(fast ships can pass right through each other between frames otherwise). The line
of centres is taken at first contact, the earlier root of |d0 + f e|^2 = 0.9^2:

```
f_c = (-(d0 . e) - sqrt((d0 . e)^2 - |e|^2 (|d0|^2 - 0.9^2))) / |e|^2
```

(At the closest approach the two can nearly coincide, and the direction of a tiny
separation is noise.) The closing speed along that line decides:

- **Over 0.06c: both are destroyed.** Equal masses, so momentum conservation puts
  the wreckage at their average velocity. The closing speed goes into throwing it
  out sideways (perpendicular to the line of centres, 0.35 of the closing speed)
  and into heat.
- **Under 0.06c: they bounce.** Restitution e = 0.4 with equal masses changes each
  ship's velocity along n by (1 + e)/2 of the closing speed, in opposite
  directions, so they part at 0.4 of the speed they met at.

Measured over 234 retrograde drops: about two thirds land, taking about a minute.
From r >= 18, 85 to 90% land; deep drops mostly die circularizing or run dry.

## 12. What is in front of what

The screen is 2D but the scene is not. A ship on the far side of the hole is seen
through light that has bent up over the shadow, so on screen it can look like it
passes *over* the hole. That is what "behind" looks like here. Several cues make
the depth readable:

**Order along a ray.** Every ray lives in one plane through the hole (section 4)
and sweeps an angle phi round it, starting at 0 at the camera. phi only grows
along the ray, so it orders everything the ray meets: disk crossings (at
`phi0 + k pi`), the planet's surface (from the ray-sphere test), and any point Q,
whose phi comes out of the inverse lens (`phi_q` for the primary image,
`2 pi - phi_q` for the secondary).

**Planet.** A ship is hidden if the planet's surface comes earlier on the ship's
own ray. One catch: near the camera-hole axis, phi hardly changes along a ray
(a point at distance z from the hole along a ray of impact parameter b has
`phi ~ atan(b/z)`, which flattens as z grows). There, two things a few units
apart can share phi to three decimals. When the two phi values are within 0.15,
the bending between them is negligible, so straight-line distance from the camera
decides instead.

**Gas.** Disk crossings sit a full pi apart, so phi ordering is unambiguous. Gas
the ray passes through before reaching the ship dims it by `(1 - alpha_k)` per
crossing; gas at the ship's own crossing dims it by `(1 - alpha_k / 2)`, since a
ship in the disk is half buried in it. A secondary image is always seen through
the near side of the disk first, so it fades behind dense gas.

**Size and brightness.** The camera is 120 M from the hole; a ship on the far
side of the planet's orbit is 40% farther than one on the near side. Ships more
than about 9 M beyond the hole's distance shrink (to a single arrowhead in
ASCII mode, by up to 40% in braille), and brightness falls by up to 40% with
distance. Tilting the view down toward
edge-on (the down arrow) makes the effect dramatic: far-side objects wrap into an
Einstein ring.

## 13. Braille: more resolution, same terminal

A braille character is a 2 x 4 grid of dots, any subset of which can be lit
(U+2800 + an 8-bit mask, one bit per dot). The renderer casts one ray per dot for
the gas, 8 per cell, through exactly the same lens geometry, and lights each dot by
ordered dithering of its own brightness B against thresholds `(k + 0.5)/8` laid out
so that a smooth gradient lights dots in a scattered order rather than row by row.
B = k/8 lights k dots, the same scale on which the ASCII ramp shows its first '.'.
A cell can only have one color, so it takes the emission-weighted mean temperature
of its dots, times its brightest dot's brightness.

The gain shows most where the image has fine structure: the shadow's edge, the
thin photon ring around it, and the lensed arc over the top.

**The planet in dots.** (Its surface is described after this.) Each dot ray is also tested against the planet (section 12's
ray-sphere test, run on that dot's own bent ray). A ray can only reach the planet
if its plane passes within one planet radius R of the planet's center P:

```
|n . P| < R        (n = the ray plane's unit normal)
```

so one dot product per dot picks a few thousand candidates out of ~10^5.

Except on the camera-hole axis: every ray plane contains that axis, so when the
planet passes in front of or behind the hole, n . P ~ 0 for *every* ray and
~20,000 dots pass. Only ~1,000 hit. The full test builds the ray's tangent line
at the planet's angle phi_p and measures the planet centre's distance from it,
which is several 3-vectors per ray. But the same distance has a scalar form.
Write P - Rp in the ray's frame, with q the planet centre's in-plane distance and
r = 1/u the ray's radius at phi_p:

```
P - Rp = (q - r) r_hat + (n . P) n
T      = alpha r_hat + beta p_hat,    alpha^2 + beta^2 = 1,   beta^2 = u^2 / (u'^2 + u^2)
d^2    = |P - Rp|^2 - ((P - Rp) . T)^2
       = (q - r)^2 + (n.P)^2 - (q - r)^2 alpha^2
       = (q - r)^2 beta^2 + (n.P)^2
```

(n has no part along T, which lies in the plane.) With u'^2 from the orbit
equation, u'^2 = 1/b^2 - u^2 + 2u^3, that is a handful of scalar operations per
candidate, exactly equal to the full test. The vector work then runs only on the
hits.

Edge-on (tilted down to ~2 degrees) that is still not enough: the camera, the
hole and the planet line up in nearly every ray plane, and ~88,000 dots pass
|n . P| < R. So the candidates come from where the planet can be, not from the
plane test:

- **Near the cell image.** The cell pass (one ray per cell) already finds the
  planet. Every dot in or within two cells of a hit cell is a candidate, plus a
  patch round each lensed image of the planet's centre, for a planet smaller
  than a cell.
- **The secondary image by impact parameter.** Light that went round the hole
  images the planet as a ring that can be thinner than a cell, which the cell
  pass misses in long arcs. Every ray in that image has nearly the same b, so
  invert the lens (`solve_b` at `2 pi - phi_q`) for 15 points on the planet
  (centre, the 6 axis points and 8 cube corners on the surface). Take their b
  range, padded by 15%, and add every dot with b in it.

The hit counts match tracing every dot, to within a dot. Edge-on at 200 x 55
the planet passing went from ~28 ms a frame to ~15 ms; at 280 x 80, with the
planet straight behind the hole as a full Einstein ring, ~28 ms. Every covered dot is on, so the limb is round to a dot rather
than a cell and the night side stays solid; shading is all in the color.

The surface is fixed to the spinning planet. Each hit's normal is rotated into the
body frame (n_b) and looked up in a height field built from plane waves:

```
h(n_b) = sum_k (1/f_k) sin(f_k (n_b . d_k) + phase_k) - sea      18 waves, f in [1.6, 7]
```

Amplitude 1/f puts most of the height in the low frequencies, so they make
continents and the high ones make coastlines. Sea level is the 62nd percentile of
h over the sphere, about 38% land. h < 0 is ocean (darkening from coastal blue to
deep blue over 0.4 of depth), h > 0 land (green below h = 0.5, browning to h = 1.8;
median land height is 0.69, so most land is green and the top quarter brown), and
above latitude ~64 degrees ice. With day = clip((lam + 0.06)/1.06, 0, 1)^0.8 (lam = cos of the sun
angle, the sun being the disk):

```
color = surface * day + night_ground * (1 - day) + air_blue * rim * (0.25 + 0.75 day)
rim   = (1 - |N . T|)^2          the limb, seen edge-on through more atmosphere
```

**Coastlines.** A cell has one color, so averaging a half-land, half-water cell
gives a murky in-between that blurs every coast. Instead each cell counts its land
and water dots and takes its color from the majority only:

```
color(cell) = weighted mean of the dots whose kind (land or water) covers more of the cell
```

The coast then falls on cell edges, but crisply: green against blue.

On the night side, towns sit on a grid 3 times finer than the light bins. A hash
of the grid cell decides which are inhabited: 5% of land below h = 0.9 natively,
and 35% of the cells in any bin a ship has landed in (landings are moved to the
nearest land bin). Towns are dim warm dots, and a cell holding one shows only its
town dots, in its warm color. Gas crossings along a dot's ray that come after the planet's phi are
dropped, and gas before it dims it through the same transmission as the gas
itself, so the disk passes in front of the planet dot by dot.

**Ships in dots.** A dot is 1/2 a cell wide and 1/4 of a cell tall. With cells 2.1
times taller than wide:

```
dot height / dot width = (2.1 / 4) / (1 / 2) = 1.05
```

So the dots are nearly square pixels, and a ship can be drawn as a real shape
rotated to any heading instead of eight glyph directions. The shape is a hull and a
nose cone in dot widths, nose along +x, pointing along the ship's attitude.
For each dot near the ship, rotate its center into the ship's frame:

```
fx   = ( ox cos a + oy sin a) / scale       along the ship
side = |-ox sin a + oy cos a|                across it
(ox, oy) = dot center - ship center, in dot widths (oy scaled by 1.05)
```

Then light the dot if it falls inside a part. Each part has a minimum half-width
of 0.55, just over half the row spacing of 1.05, so a thin truss always lands on a
row of dot centers instead of slipping between them. Far ships draw at up to 40%
smaller scale.

A cell still has one color, so when dots from different parts share a cell the
highest priority wins: nose, then hull, then plume. Each ship dot is
also depth-tested against the planet on its own dot ray, so a ship crossing
behind the limb is clipped mid-sprite. Plumes, jump streaks (one dot per step
along the line) and flashes (a core plus a ring of sparks) use the same canvas.

The canvas merges with what is under it rather than replacing whole cells: gas
and planet dots stay except within a one-dot halo (each overlay dot and its four
neighbours), and a shared cell's color blends the two with overlay dots counting
double. The halo keeps a ship's outline readable inside the disk without cutting
a 2 x 4 hole around every cell it touches.

Cost: 8x the gas rays. The dot rays are stored grouped by cell so no reshuffling is
needed per frame, crossings that miss the disk are dropped once at build time, and
colors are computed per cell rather than per dot. About 10 ms at 200 x 55 cells.
The fluid grid is 160 x 512 so its cells are about one dot wide at r ~ 10.

The dot geometry (8 rays per cell, each traced through the lens table) takes 20 to
130 ms to build, and has to be rebuilt whenever zoom or tilt changes. So input only
marks the view stale and it is rebuilt once per frame, however many wheel ticks
arrived; the braille geometry is built on a background thread once zooming pauses
(numpy releases the GIL for the heavy array work), and the gas draws as ASCII for
the frame or two that takes. Scrolling holds 24 fps.
