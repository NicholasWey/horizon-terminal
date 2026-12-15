"""Render frames to PNG without a terminal, for checking how it looks.

    python tools/preview.py out.png --cols 140 --rows 44 --seconds 20 --ships 3
"""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from lens import LensTable  # noqa: E402
from render import Renderer, View  # noqa: E402
from sim import Scene  # noqa: E402
from world import v_circ  # noqa: E402

FONT_CANDIDATES = [
    str(Path.home() / "AppData/Local/Microsoft/Windows/Fonts/CaskaydiaCoveNerdFont-Regular.ttf"),
    "C:/Windows/Fonts/CascadiaMono.ttf",
    "/usr/share/fonts/TTF/CaskaydiaCoveNerdFontMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cols", type=int, default=140)
    ap.add_argument("--rows", type=int, default=44)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--ships", type=int, default=0)
    ap.add_argument("--puffs", type=int, default=0)
    ap.add_argument("--tilt", type=float, default=9.0)
    ap.add_argument("--zoom", type=float, default=1.0, help="0.25 (far out) to 2.5")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--planet-psi", type=float, default=None,
                    help="planet azimuth at the end of the run (0 = between camera and hole)")
    ap.add_argument("--lights", type=int, default=0, help="pretend this many ships have landed")
    ap.add_argument("--mode", choices=("braille", "ascii"), default="braille", help="how the gas is drawn")
    a = ap.parse_args()

    lens = LensTable(120.0)
    view = View(lens, a.cols, a.rows, incl_deg=a.tilt, zoom=a.zoom)
    scene = Scene(seed=a.seed, persist=False)
    for _ in range(a.lights):
        scene.planet.lights.add((int(scene.rng.integers(2, 8)), int(scene.rng.integers(0, 24))))
    if a.planet_psi is not None:
        from sim import TIME_SCALE
        scene.planet.psi0 = a.planet_psi - scene.planet.om * a.seconds * TIME_SCALE
    for i in range(a.ships):
        r = 26.0 + 4 * i
        psi = 0.9 + 2.1 * i
        x, z = r * math.sin(psi), r * math.cos(psi)
        vc = float(v_circ(r)) * (0.9 - 0.12 * i)
        scene.drop_ship(x, z, vc * z / r, -vc * x / r)
    for i in range(a.puffs):
        psi = 4.0 + 1.3 * i
        scene.puff_gas(18 * math.sin(psi), 18 * math.cos(psi))
    fps = 24
    for _ in range(int(a.seconds * fps)):
        scene.update(1.0 / fps)
    renderer = Renderer()
    renderer.mode = a.mode
    chars, color = renderer.render(view, scene)

    font = next((ImageFont.truetype(f, 16) for f in FONT_CANDIDATES if Path(f).exists()), None)
    cw = int(round(font.getlength("M")))
    ch = int(round(cw * 2.1))
    img = Image.new("RGB", (a.cols * cw, a.rows * ch), (12, 12, 18))
    d = ImageDraw.Draw(img)
    for r in range(a.rows):
        for c in range(a.cols):
            g = chars[r, c]
            if g != " ":
                d.text((c * cw, r * ch), g, font=font, fill=tuple(int(v) for v in color[r, c]))
    img.save(a.out)
    print(f"{a.out}  ships={len(scene.ships)} gas={scene.fluid.total_mass:.0f} "
          f"landed={scene.landed} lost={scene.lost}")


if __name__ == "__main__":
    main()
