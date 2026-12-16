"""Turn rendered cells (chars + colors) into RGB pixels, without a terminal.

Shared by preview.py (one PNG) and record.py (video and GIF). Each glyph is drawn
once with the font into an alpha mask; a frame is then a gather from that atlas,
so painting costs the same whatever is on screen.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    str(Path.home() / "AppData/Local/Microsoft/Windows/Fonts/CaskaydiaCoveNerdFont-Regular.ttf"),
    "C:/Windows/Fonts/CascadiaMono.ttf",
    "/usr/share/fonts/TTF/CaskaydiaCoveNerdFontMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]

BACKGROUND = (12, 12, 18)
CELL_ASPECT = 2.1        # cell height / width, as the renderer assumes


class Painter:
    def __init__(self, size=16, font_path=None):
        path = font_path or next((f for f in FONT_CANDIDATES if Path(f).exists()), None)
        if path is None:
            raise SystemExit("no monospace font found: pass font_path")
        self.font = ImageFont.truetype(path, size)
        self.cw = max(int(round(self.font.getlength("M"))), 1)
        self.ch = max(int(round(self.cw * CELL_ASPECT)), 2)
        self.index = {" ": 0}
        self.atlas = [np.zeros((self.ch, self.cw), np.float32)]
        self.bg = np.array(BACKGROUND, np.float32)

    def _glyph(self, g):
        im = Image.new("L", (self.cw, self.ch), 0)
        ImageDraw.Draw(im).text((0, 0), g, font=self.font, fill=255)
        self.index[g] = len(self.atlas)
        self.atlas.append(np.asarray(im, np.float32) / 255.0)

    def paint(self, chars, color):
        """chars (rows, cols) of single characters, color (rows, cols, 3) in 0..255.
        Returns uint8 pixels (rows * ch, cols * cw, 3)."""
        rows, cols = chars.shape
        uniq, inv = np.unique(chars, return_inverse=True)
        for g in uniq:
            if g not in self.index:
                self._glyph(g)
        lut = np.array([self.index[g] for g in uniq])
        atlas = np.stack(self.atlas)
        a = atlas[lut[inv.reshape(rows, cols)]]                  # (rows, cols, ch, cw)
        a = a.transpose(0, 2, 1, 3)[..., None]                   # (rows, ch, cols, cw, 1)
        col = np.asarray(color, np.float32)[:, None, :, None, :]  # (rows, 1, cols, 1, 3)
        px = self.bg + a * (col - self.bg)
        return np.clip(px, 0, 255).astype(np.uint8).reshape(rows * self.ch, cols * self.cw, 3)
