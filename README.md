# horizon-terminal

A black hole that lives in a terminal window. A sibling of
[orb-terminal](../orb-terminal): not a splash screen, something you leave running.

- The accretion disk turns, Doppler-bright on the side coming toward you, its far
  side lensed up over the top of the shadow. Real Schwarzschild light bending.
- The gas is a real 2D fluid: it orbits, shears hot clumps into spiral arcs,
  carries pressure waves, and slowly drifts inward to be swallowed. Puffs splash
  into it and spread, engine plumes leave wakes, and the planet raises faint
  spiral wakes in the outer gas.
- A planet orbits at a safe distance: oceans, continents and ice caps, a blue
  limb, and towns glowing on its night side. When it passes behind the hole you
  see it lensed, twice.
- Ships drop out of light speed and **try** to reach the planet with finite thrust
  and fuel. They have to turn their engines to burn: the nose always points
  where the thrust goes. Some make it, and each one that lands adds a cluster of
  city lights on the planet's night side, kept between runs. Some don't: they are torn apart, and their
  dust joins the disk, reddening as it sinks. Some come in too fast and crash,
  ploughing up a spray of hot gas from the planet's surface. Ships that meet
  bump gently or, too fast, destroy each other.

## Run

Needs Python 3.9+ and numpy. Windows Terminal, kitty, or any terminal with
true color and SGR mouse support.

```
pip install numpy
python horizon.py
```

Options: `--demo` (ships arrive often), `--fresh` (ignore and don't save the
planet's lights), `--fps 24`, `--seed N`, `--seconds N` (quit after N seconds).

## Controls

| | |
|---|---|
| **left-drag** | Jump a ship in. Press where it drops out of light speed, drag to aim, release. The drag length sets its leftover speed (shown in c). |
| **left-click** | Jump a ship in on a gentle orbit at that spot. |
| **right-click** | A puff of gas. Hold to pour a steady stream (it follows the cursor). |
| **wheel**, `+` `-`, `←` `→` | Zoom (from 4x wider than the start to 2.5x closer) |
| `↑` `↓` | Tilt the view |
| `s` / `g` | Random ship / random gas |
| `space` | Pause |
| `m` | Braille dots (default, 2 x 4 per character: gas, planet, ships) or ASCII |
| `i` | Info line (landed, lost, ships, gas, mode) |
| `h` | Help |
| `q`, `Esc` | Quit |

A ship dropped far out, moving roughly with the disk, usually makes it. One dropped
deep in the well, or too slow to orbit, burns hard (watch the plume sputter as it
runs dry) and usually loses.

Ships keep the direction you throw them. One dropped the wrong way round settles
into a backwards orbit, then (if its tanks allow) sails out on a long arc, turns
around near the top where it is nearly still, and falls back onto the planet.

For more detail, shrink the terminal font (Ctrl and minus): the picture fills
whatever grid it gets.

## How it works

Every equation is derived in [MATH.md](MATH.md). In short:

- `lens.py` integrates the light orbit equation `u'' + u = 3u^2` once for a grid of
  impact parameters. Each screen cell is one ray; its path is read off the table.
- `render.py` finds where each ray crosses the disk plane (direct image, lensed
  image, photon ring), looks up the gas there and applies Doppler and gravitational
  shift. Ships, stars and flashes are placed by running the lens backwards, and
  depth-tested against the planet and the gas along their own rays.
- `fluid.py` is the disk: continuity, momentum and heat on the polar grid, with
  orbital motion done as an exact per-ring shift (FARGO) so it never smears.
- `world.py` has gravity: the force `a = -(1/r^2 + 3h^2/r^4) r_hat` traces exact
  Schwarzschild orbits for ships. Also the grid and the planet.
- `ships.py` holds the guidance law: climb, phase, close, or drift when empty.
- `sim.py` is the scene and its ambient life; `term.py` is raw input and mouse;
  `horizon.py` is the loop.

## Files

```
horizon.py        entry point and main loop
lens.py           light-bending lookup table
render.py         cells, compositing, overlays
fluid.py          the disk as a 2D fluid
world.py          gravity, polar grid, planet
ships.py          ships and their guidance
sim.py            scene, ambient events, saved lights
term.py           terminal modes, raw input, SGR mouse (Windows + Unix)
tools/preview.py  render a frame to PNG without a terminal
tests/            physics, input parsing, rendering
MATH.md           derivations
```

Planet lights are saved to `~/.horizon-terminal.json`.

## Tests

```
python -m pytest -q
```
