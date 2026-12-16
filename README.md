# horizon-terminal

**A black hole that lives in your terminal.** Real Schwarzschild light bending, a
disk of gas that moves as a fluid, and ships that try (and often fail) to land on
the planet orbiting it. Made to be left running in a corner of the screen.

![A lensed black hole drawn in braille characters: ships jump in, one lands, the planet passes behind the hole and is lensed into an arc, and a ship crashes into the planet.](media/demo.gif)

## What you're looking at

- **The black hole.** Light bends around it on its way to the camera, so the far
  side of the disk shows up arched over the top of the shadow and again under it.
  The side coming toward you is Doppler-brightened.
- **The disk.** A real 2D fluid: gas orbits, shears clumps into spiral arcs,
  carries pressure waves and slowly drifts inward to be swallowed.
- **The planet.** Oceans, continents and ice caps, with towns glowing on the
  night side. When it passes behind the hole you see it twice, or as a ring.
- **The ships.** They drop out of light speed and try to reach the planet with
  finite thrust and fuel, flying real relativistic orbits. Each has to turn its
  nose toward where it wants to accelerate before it can burn, and its exhaust
  pushes and heats the gas it blows through.
  - Ships that land add a cluster of city lights, kept between runs.
  - Ships that fall too deep are torn apart, and their dust joins the disk.
  - Ships that hit the planet too fast plough up a spray of hot gas.
  - Ships that meet bump gently or, if fast enough, destroy each other.

## Run

Needs Python 3.9+ and numpy, and a terminal with true color and SGR mouse
support. Tested in Windows Terminal, kitty and Ghostty, and it doesn't depend on
the shell (bash, zsh, PowerShell). Most modern terminals should work.

```
pip install numpy
python horizon.py
```

| Option | |
|---|---|
| `--demo` | Ships arrive often |
| `--fresh` | Ignore the saved city lights, and don't save new ones |
| `--fps N` | Frame rate (default 24) |
| `--seed N` | Fixed random seed |
| `--seconds N` | Quit after N seconds |

For more detail, shrink the terminal font (Ctrl and minus): the picture fills
whatever grid it gets.

## Controls

| | |
|---|---|
| **left-drag** | Jump a ship in. Press where it drops out of light speed, drag to aim, release. The drag length sets its leftover speed (shown in c). |
| **left-click** | Jump a ship in on a gentle orbit at that spot |
| **right-click** | A puff of gas. Hold to pour a steady stream (it follows the cursor). |
| **wheel**, `+` `-`, `←` `→` | Zoom (from 4x wider than the start to 2.5x closer) |
| `↑` `↓` | Tilt the view |
| `s` / `g` | Random ship / random gas |
| `space` | Pause |
| `m` | Braille dots (default, 2 x 4 per character) or plain ASCII |
| `i` | Info line (landed, lost, ships, gas, mode) |
| `c` `c` | Clear the city lights and the landed / lost counts. Press twice within 3 seconds: the first press only asks. |
| `h` | Help |
| `q`, `Esc` | Quit |

**Tips.** A ship dropped far out, moving roughly with the disk, usually makes it.
One dropped deep in the well, or too slow to orbit, burns hard (watch its wake
glow in the gas, and its plume sputter as it runs dry) and usually loses.

Ships keep the direction you throw them. One thrown the wrong way round settles
into a backwards orbit, then (if its tanks allow) sails out on a long arc, turns
around near the top where it is nearly still, and falls back onto the planet.
Ships flung too fast to stop are carried out of the system and jump away.

## How it works

Every equation is derived step by step in [MATH.md](MATH.md). In short:

- `lens.py` integrates the light orbit equation `u'' + u = 3u^2` once, for a grid
  of impact parameters. Each screen dot is one ray, and its path is read off the
  table.
- `render.py` finds where each ray crosses the disk plane (direct image, lensed
  image, photon ring), looks up the gas there and applies Doppler and
  gravitational shift. The planet is traced along the same bent rays. Ships,
  stars and flashes are placed by running the lens backwards, and depth-tested
  against the planet and the gas along their own rays.
- `fluid.py` is the disk: continuity, momentum and heat on a polar grid, with
  orbital motion done as an exact per-ring shift (FARGO) so it never smears.
- `world.py` has gravity: the force `a = -(1/r^2 + 3h^2/r^4) r_hat` traces exact
  Schwarzschild orbits for the ships. Also the grid and the planet.
- `ships.py` is the guidance law: climb, phase, close, or drift when empty, with
  a finite turn rate.
- `sim.py` is the scene: events, crashes, collisions and the saved lights.
  `term.py` is raw input and mouse, and `horizon.py` is the main loop.

## Recording

`tools/record.py` renders a clip straight from the simulation, without a
terminal, with the same font the terminal uses. It needs Pillow and ffmpeg on the
PATH. The run is scripted (fixed seed, ships and gas at set times), so the same
command always gives the same clip.

```
pip install pillow
python tools/record.py media/demo.gif                                   # this README's clip
python tools/record.py demo.mp4 --cols 200 --rows 60 --font 12          # 1400 x 900 video
```

The format follows the file extension: `.gif`, `.mp4` or `.webm`. Other options:
`--seconds`, `--fps`, `--zoom`, `--tilt`, `--script quiet` (no events, just the
disk and planet), and `--planet-psi` (where the planet is halfway through: pi, the
default, is behind the hole). `tools/preview.py` renders a single frame to PNG
the same way.

## Files

```
horizon.py         entry point and main loop
lens.py            light-bending lookup table
render.py          rays, compositing, braille, overlays
fluid.py           the disk as a 2D fluid
world.py           gravity, polar grid, planet
ships.py           ships and their guidance
sim.py             scene, events, crashes, saved lights
term.py            terminal modes, raw input, SGR mouse (Windows + Unix)
tools/record.py    record a GIF or video without a terminal
tools/preview.py   render one frame to PNG
tools/frames.py    paints rendered cells into pixels (shared by both)
tests/             physics, input parsing, rendering
MATH.md            derivations
```

City lights are saved to `~/.horizon-terminal.json`.

## Tests

```
pip install pytest
python -m pytest -q
```
