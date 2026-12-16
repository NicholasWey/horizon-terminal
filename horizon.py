#!/usr/bin/env python3
"""horizon: a black hole that lives in a terminal window.

    python horizon.py            run it
    python horizon.py --demo     ships arrive often, for showing it off
    python horizon.py --fresh    ignore the saved planet lights

Mouse:  left-drag   jump a ship in (drop point, then direction and speed)
        left-click  jump a ship in on a gentle orbit
        right-click puff of gas (hold to pour a steady stream)
        wheel       zoom
Keys:   arrows tilt and zoom, s random ship, g random gas, space pause,
        m braille dots / ASCII, i info, c c clear city lights and stats, h help, q quit
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

from lens import LensTable
from render import ASPECT, Renderer, View, rot_y
from sim import Scene
from term import Terminal
from world import v_circ

R_CAM = 120.0
CLEAR_WINDOW = 3.0               # seconds to confirm clearing with a second c
ZOOM_MIN, ZOOM_MAX = 0.25, 2.5   # zoomed all the way out, the view is ~4x wider
HINT = "drag: jump a ship in · right-click (hold): gas · ↑↓ tilt · +/- zoom · h help · q quit"
HELP = [
    "left-drag    jump a ship in: press where it drops out, drag to aim, release",
    "left-click   jump a ship in on a gentle orbit",
    "right-click  puff of gas; hold to pour",
    "↑ ↓          tilt      ← → / + - / wheel   zoom",
    "s  random ship    g  random gas    space  pause",
    "m  braille dots / ascii            i  info",
    "c c  clear city lights and stats (press twice)",
    "h  this help      q  quit",
]


def encode(chars, color):
    rows = chars.shape[0]
    q = np.clip(color, 0, 255).astype(np.int32) // 4 * 4
    keys = (q[..., 0] << 16) | (q[..., 1] << 8) | q[..., 2]
    out = ["\x1b[?2026h"]
    for r, (row_c, row_k) in enumerate(zip(chars.tolist(), keys.tolist())):
        out.append(f"\x1b[{r + 1};1H")
        prev = -1
        for c, k in zip(row_c, row_k):
            if c == " ":
                out.append(" ")
                continue
            if k != prev:
                out.append(f"\x1b[38;2;{k >> 16};{(k >> 8) & 255};{k & 255}m")
                prev = k
            out.append(c)
    out.append("\x1b[0m\x1b[?2026l")
    return "".join(out)


class App:
    def __init__(self, args):
        self.args = args
        self.lens = LensTable(R_CAM)
        self.scene = Scene(seed=args.seed, persist=not args.fresh, demo=args.demo)
        self.renderer = Renderer()
        self.renderer.block_on_sub = False
        self.dirty = False              # view needs rebuilding (zoom / tilt changed)
        self.changed_at = 0.0
        self.tilt = 9.0
        self.zoom = 1.0
        self.view: View                  # built by rebuild() on the first frame
        self.size = (0, 0)
        self.drag: tuple[int, int, int, int] | None = None   # (col0, row0, col, row) held
        self.pour: tuple[int, int] | None = None             # (col, row) while right is held
        self.paused = False
        self.show_info = False
        self.show_help = False
        self.clear_armed = -1e9        # when c was first pressed; a second c within
        self.cleared_at = -1e9         # CLEAR_WINDOW seconds clears the record
        self.started = time.monotonic()

    # ------------------------------------------------------------ geometry
    def rebuild(self, cols, rows):
        self.size = (cols, rows)
        self.view = View(self.lens, cols, rows, incl_deg=self.tilt, zoom=self.zoom)
        self.dirty = False
        self.changed_at = time.monotonic()

    def world_point(self, col, row):
        P = self.view.plane_point(col, row)
        W = rot_y(P[None, :], self.scene.theta_cam)[0]
        return W[0], W[2]

    # ---------------------------------------------------------------- input
    def handle(self, ev):
        if ev[0] == "key":
            k = ev[1]
            if k in ("q", "Q", "esc", "\x03"):
                return False
            if k == " ":
                self.paused = not self.paused
            elif k in ("up", "down"):
                self.tilt = float(np.clip(self.tilt + (1.5 if k == "up" else -1.5), 2.0, 40.0))
                self.dirty = True
            elif k in ("+", "=", "right", "-", "_", "left"):
                f = 1.1 if k in ("+", "=", "right") else 1 / 1.1
                self.zoom = float(np.clip(self.zoom * f, ZOOM_MIN, ZOOM_MAX))
                self.dirty = True
            elif k in ("s", "S"):
                self.scene.random_ship()
            elif k in ("g", "G"):
                psi = self.scene.rng.uniform(0, 2 * math.pi)
                r = self.scene.rng.uniform(14, 30)
                self.scene.puff_gas(r * math.sin(psi), r * math.cos(psi))
            elif k in ("m", "M"):
                r = self.renderer
                r.mode = "ascii" if r.mode == "braille" else "braille"
            elif k in ("i", "I"):
                self.show_info = not self.show_info
            elif k in ("h", "H", "?"):
                self.show_help = not self.show_help
            elif k in ("c", "C"):
                now = time.monotonic()
                if now - self.clear_armed < CLEAR_WINDOW:
                    self.scene.reset_record()
                    self.clear_armed, self.cleared_at = -1e9, now
                else:
                    self.clear_armed = now
            return True

        _, button, col, row, kind = ev
        if kind != "wheel" and self.dirty:
            self.rebuild(*self.size)            # clicks must map through the current view
        if kind == "wheel":
            f = 1.1 if button == 0 else 1 / 1.1
            self.zoom = float(np.clip(self.zoom * f, ZOOM_MIN, ZOOM_MAX))
            self.dirty = True
        elif button == 2 and kind == "press":
            self.scene.puff_gas(*self.world_point(col, row))
            self.pour = (col, row)
        elif button == 2 and kind == "drag":
            self.pour = (col, row)              # the stream follows the cursor
        elif button == 2 and kind == "release":
            self.pour = None
        elif button == 0 and kind == "press":
            self.drag = (col, row, col, row)
        elif kind == "drag" and self.drag:
            self.drag = (self.drag[0], self.drag[1], col, row)
        elif kind == "release" and self.drag:
            self.release_drag(self.drag, col, row)
        return True

    def pour_step(self, real_dt):
        """Called every frame: the terminal only reports the mouse when it moves, so a
        held, still right button is remembered here and keeps pouring."""
        if self.pour is not None:
            self.scene.pour_gas(*self.world_point(*self.pour), real_dt)

    def drag_velocity(self, c0, r0, c1, r1):
        x0, z0 = self.world_point(c0, r0)
        x1, z1 = self.world_point(c1, r1)
        return x0, z0, (x1 - x0) / 40.0, (z1 - z0) / 40.0

    def release_drag(self, drag, col, row):
        c0, r0, _, _ = drag
        self.drag = None
        x, z, vx, vz = self.drag_velocity(c0, r0, col, row)
        if abs(col - c0) + abs(row - r0) <= 1:
            # A plain click: arrive on a gentle prograde orbit.
            r = max(math.hypot(x, z), 3.5)
            vc = float(v_circ(r)) * 0.97
            vx, vz = vc * z / r, -vc * x / r
        self.scene.drop_ship(x, z, vx, vz)

    # ------------------------------------------------------------------- ui
    def draw_ui(self, chars, color):
        rows, cols = chars.shape

        def text(r, c, s, rgb):
            for i, ch in enumerate(s):
                if 0 <= r < rows and 0 <= c + i < cols:
                    chars[r, c + i] = ch
                    color[r, c + i] = rgb

        dim = np.array([120.0, 130.0, 160.0])
        age = time.monotonic() - self.started
        if self.show_help:
            for i, line in enumerate(HELP):
                text(rows - len(HELP) - 1 + i, 2, line, dim * 1.2)
        elif age < 14.0:
            k = min(1.0, (14.0 - age) / 4.0)
            text(rows - 1, 2, HINT[: max(0, cols - 4)], dim * k)
        if self.show_info:
            s = self.scene
            text(0, 2, f"landed {s.landed} · lost {s.lost} · ships {len(s.ships)}"
                       f" · gas {s.fluid.total_mass:.0f} · tilt {self.tilt:.0f}°"
                       f" · {self.renderer.mode}", dim)
        if self.paused:
            text(0, cols - 9, "paused", dim)
        now = time.monotonic()
        if now - self.clear_armed < CLEAR_WINDOW:
            msg = "press c again to clear all city lights and stats"
            text(rows - 2, max((cols - len(msg)) // 2, 0), msg, np.array([255.0, 170.0, 90.0]))
        elif now - self.cleared_at < 2.0:
            msg = "city lights and stats cleared"
            text(rows - 2, max((cols - len(msg)) // 2, 0), msg, dim * 1.2)
        if self.drag:
            c0, r0, c1, r1 = self.drag
            cyan = np.array([150.0, 210.0, 255.0])
            n = int(max(abs(c1 - c0), abs(r1 - r0) * ASPECT)) + 1
            for i in range(1, n):
                f = i / n
                c, r = round(c0 + (c1 - c0) * f), round(r0 + (r1 - r0) * f)
                if 0 <= r < rows and 0 <= c < cols and i % 2 == 0:
                    chars[r, c] = "·"
                    color[r, c] = cyan * (0.4 + 0.6 * f)
            text(r0, c0, "◇", cyan)
            if (c1, r1) != (c0, r0):
                _, _, vx, vz = self.drag_velocity(c0, r0, c1, r1)
                text(r1, c1 + 2, f"{min(math.hypot(vx, vz), 0.6):.2f}c", cyan * 0.8)

    # ----------------------------------------------------------------- loop
    def run(self):
        fps = self.args.fps
        frame = 1.0 / fps
        last = time.monotonic()
        with Terminal() as term:
            try:
                while True:
                    size = term.size()
                    if size != self.size:
                        self.rebuild(*size)
                        term.write("\x1b[2J")
                    for ev in term.events():
                        if not self.handle(ev):
                            return
                    # However many wheel ticks or key repeats arrived, rebuild once.
                    if self.dirty:
                        self.rebuild(*self.size)
                    now = time.monotonic()
                    # Once zooming or tilting has paused, build the braille geometry
                    # in the background; until then the gas draws as ASCII.
                    if (self.renderer.mode == "braille" and not self.view.sub_ready
                            and now - self.changed_at > 0.12):
                        self.view.warm()
                    if self.args.seconds and now - self.started > self.args.seconds:
                        return
                    if not self.paused:
                        self.pour_step(now - last)
                        self.scene.update(now - last)
                    last = now
                    chars, color = self.renderer.render(self.view, self.scene, ui=self.draw_ui)
                    term.write(encode(chars, color))
                    spare = frame - (time.monotonic() - now)
                    if spare > 0:
                        time.sleep(spare)
            except KeyboardInterrupt:
                pass
            finally:
                self.scene.save()


def main():
    ap = argparse.ArgumentParser(description="A black hole in your terminal.")
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--demo", action="store_true", help="ships arrive often")
    ap.add_argument("--fresh", action="store_true", help="ignore and don't save planet lights")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seconds", type=float, default=0, help="quit after this long (0: never)")
    args = ap.parse_args()
    if not sys.stdout.isatty():
        print("horizon needs a terminal.", file=sys.stderr)
        return 1
    App(args).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
