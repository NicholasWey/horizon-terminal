"""Record a clip straight from the simulation, without a terminal: MP4, WebM or GIF.

    python tools/record.py demo.gif                    # the README clip
    python tools/record.py demo.mp4 --cols 200 --rows 60 --font 12 --seconds 20

Frames are rendered exactly as the terminal would show them and painted with the
same font, then piped into ffmpeg (which must be on PATH). The run is scripted
(fixed seed, ships and gas at set times), so the same command gives the same clip.

GIFs are made in two passes through a lossless intermediate: one pass picks a
palette from every frame, the next maps the frames onto it. Without that, 256
colours shared by an orange disk, a blue planet and white ships band badly.
"""

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lens import LensTable  # noqa: E402
from render import Renderer, View  # noqa: E402
from sim import TIME_SCALE, Scene  # noqa: E402
from tools.frames import Painter  # noqa: E402
from world import v_circ  # noqa: E402

SIM_DT = 1.0 / 24.0      # the simulation never steps longer than the live app's frame


def gentle(scene, r, psi, speed=0.97):
    """A ship as a plain left-click drops it: prograde, near circular speed."""
    x, z = r * math.sin(psi), r * math.cos(psi)
    vc = float(v_circ(r)) * speed
    scene.drop_ship(x, z, vc * z / r, -vc * x / r)


def at_planet(scene, ahead, dist, rel_speed, bearing=0.5):
    """A ship thrown at the planet too fast to stop: it starts `dist` from where the
    planet will be `ahead` real seconds later and closes on it at rel_speed (c),
    relative to the planet. bearing (rad) turns the start point off the radial
    line, so the hit is glancing rather than head-on."""
    t = scene.t + ahead * TIME_SCALE
    px, pz = scene.planet.pos(t)
    qx, qz = scene.planet.pos(t + 1.0)
    pvx, pvz = qx - px, qz - pz                            # planet velocity (per M)
    r = math.hypot(px, pz)
    ux, uz = px / r, pz / r
    c, s_ = math.cos(bearing), math.sin(bearing)
    ox, oz = c * ux - s_ * uz, s_ * ux + c * uz            # unit vector, start side
    scene.drop_ship(px + ox * dist, pz + oz * dist,
                    pvx - ox * rel_speed, pvz - oz * rel_speed)


SCRIPTS = {
    # Seconds into the clip: what happens. The planet is placed so it passes
    # behind the hole halfway through.
    "showcase": [
        (0.3, lambda s: gentle(s, 32.0, 1.25)),                  # jumps in, far out
        (1.0, lambda s: at_planet(s, 1.0, 6.0, 0.03, 0.4)),      # lands at ~4.5 s
        (2.2, lambda s: gentle(s, 12.5, -1.0, speed=0.9)),       # deep: burns to climb
        (4.5, lambda s: s.puff_gas(20 * math.sin(2.6), 20 * math.cos(2.6))),
        (9.5, lambda s: at_planet(s, 1.0, 10.0, 0.45, 0.5)),     # too fast: crashes
        (11.0, lambda s: gentle(s, 36.0, -2.2)),
    ],
    "quiet": [],
}


def main():
    ap = argparse.ArgumentParser(description="Record a clip of horizon-terminal.")
    ap.add_argument("out", help="output file: .gif, .mp4 or .webm")
    ap.add_argument("--cols", type=int, default=140)
    ap.add_argument("--rows", type=int, default=44)
    ap.add_argument("--font", type=int, default=10, help="font size in px (cell width ~0.6x)")
    ap.add_argument("--seconds", type=float, default=14.0)
    ap.add_argument("--fps", type=float, default=None, help="default 20 for GIF, 30 for video")
    ap.add_argument("--warmup", type=float, default=10.0, help="sim seconds before recording")
    ap.add_argument("--script", choices=sorted(SCRIPTS), default="showcase")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--tilt", type=float, default=9.0)
    ap.add_argument("--zoom", type=float, default=1.0)
    ap.add_argument("--planet-psi", type=float, default=math.pi,
                    help="planet azimuth halfway through the clip (pi = behind the hole)")
    ap.add_argument("--lights", type=int, default=8, help="city lights already on the planet")
    ap.add_argument("--mode", choices=("braille", "ascii"), default="braille")
    a = ap.parse_args()

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg not found on PATH")
    out = Path(a.out)
    kind = out.suffix.lower()
    if kind not in (".gif", ".mp4", ".webm"):
        raise SystemExit("output must end in .gif, .mp4 or .webm")
    fps = a.fps or (20.0 if kind == ".gif" else 30.0)

    lens = LensTable(120.0)
    view = View(lens, a.cols, a.rows, incl_deg=a.tilt, zoom=a.zoom)
    scene = Scene(seed=a.seed, persist=False)
    for _ in range(a.lights):
        scene.planet.lights.add((int(scene.rng.integers(2, 8)), int(scene.rng.integers(0, 24))))
    mid = a.warmup + a.seconds / 2
    scene.planet.psi0 = a.planet_psi - scene.planet.om * mid * TIME_SCALE
    renderer = Renderer()
    renderer.mode = a.mode
    painter = Painter(a.font)

    def step(dt):
        n = max(int(math.ceil(dt / SIM_DT - 1e-9)), 1)
        for _ in range(n):
            scene.update(dt / n)

    t0 = time.perf_counter()
    for _ in range(int(round(a.warmup * 24))):
        step(SIM_DT)

    w, h = a.cols * painter.cw, a.rows * painter.ch
    w2, h2 = w + (w & 1), h + (h & 1)          # video encoders want even sizes
    # A GIF goes through a lossless intermediate first (see the module docstring).
    tmp = Path(tempfile.mkdtemp(prefix="horizon-rec-")) if kind == ".gif" else Path()
    if kind == ".gif":
        dest = ["-c:v", "ffv1", str(tmp / "lossless.mkv")]
    elif kind == ".mp4":
        dest = ["-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(out)]
    else:
        dest = ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "24", "-pix_fmt", "yuv420p", str(out)]
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-",
           "-vf", f"pad={w2}:{h2}:0:0:0x0C0C12"] + dest
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    pipe = enc.stdin
    assert pipe is not None                    # always set with stdin=PIPE

    events = sorted(SCRIPTS[a.script], key=lambda e: e[0])
    n_frames = int(round(a.seconds * fps))
    k = 0
    for i in range(n_frames):
        t = i / fps
        while k < len(events) and events[k][0] <= t:
            events[k][1](scene)
            k += 1
        chars, color = renderer.render(view, scene)
        pipe.write(painter.paint(chars, color).tobytes())
        step(1.0 / fps)
        if (i + 1) % int(fps) == 0:
            print(f"\r  {i + 1}/{n_frames} frames", end="", flush=True)
    pipe.close()
    if enc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print()

    if kind == ".gif":
        src, pal = str(tmp / "lossless.mkv"), str(tmp / "palette.png")
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", src,
                        "-vf", "palettegen=max_colors=256:stats_mode=full", pal], check=True)
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", src, "-i", pal,
                        "-lavfi", "paletteuse=dither=none:diff_mode=rectangle",
                        "-loop", "0", str(out)], check=True)
        shutil.rmtree(tmp, ignore_errors=True)

    mb = out.stat().st_size / 1e6
    print(f"{out}  {w2}x{h2}, {n_frames} frames at {fps:g} fps, {mb:.1f} MB, "
          f"{time.perf_counter() - t0:.0f} s  (landed {scene.landed}, lost {scene.lost})")


if __name__ == "__main__":
    main()
