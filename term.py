"""Terminal setup, raw input and SGR mouse, for Windows Terminal and Unix terminals.

Mouse reporting uses xterm modes 1002 (report motion while a button is held) and
1006 (SGR encoding: ESC [ < button ; col ; row M|m). On Windows the console is
switched to virtual-terminal input, so those sequences arrive as ordinary key
events, read with ReadConsoleInputW.
"""

import os
import re
import sys

ENTER = "\x1b[?1049h\x1b[?25l\x1b[?1002h\x1b[?1006h\x1b[2J"
LEAVE = "\x1b[?1006l\x1b[?1002l\x1b[0m\x1b[?25h\x1b[?1049l"

_SGR = re.compile(r"\x1b\[<(\d+);(\d+);(\d+)([Mm])")
_ARROW = re.compile(r"\x1b\[([ABCD])")
_ARROW_NAMES = {"A": "up", "B": "down", "C": "right", "D": "left"}


def parse(buf):
    """Split raw input into events. Returns (events, leftover).

    Events: ("key", ch) | ("key", "up"/"down"/"left"/"right"/"esc")
            ("mouse", button, col, row, kind) with kind in press/drag/release,
            col and row zero-based.
    """
    events = []
    i = 0
    n = len(buf)
    while i < n:
        ch = buf[i]
        if ch != "\x1b":
            events.append(("key", ch))
            i += 1
            continue
        m = _SGR.match(buf, i)
        if m:
            code, col, row, fin = int(m[1]), int(m[2]) - 1, int(m[3]) - 1, m[4]
            button = code & 3
            if code & 64:
                kind = "wheel"
            elif fin == "m":
                kind = "release"
            elif code & 32:
                kind = "drag"
            else:
                kind = "press"
            events.append(("mouse", button, col, row, kind))
            i = m.end()
            continue
        m = _ARROW.match(buf, i)
        if m:
            events.append(("key", _ARROW_NAMES[m[1]]))
            i = m.end()
            continue
        rest = buf[i:]
        if rest == "\x1b":
            events.append(("key", "esc"))
            i = n
            continue
        if rest.startswith("\x1b[") and not re.search(r"[A-Za-z~]", rest[2:]):
            return events, rest          # incomplete sequence: keep for next read
        # Unknown escape sequence: skip through its final byte.
        m = re.match(r"\x1b\[[0-9;<?]*[A-Za-z~]", rest)
        i += m.end() if m else 1
    return events, ""


class Terminal:
    def __init__(self):
        # sys.platform rather than os.name: type checkers understand it, so each
        # platform's branch below is checked only on that platform.
        self.windows = sys.platform == "win32"
        self._pending = ""

    # ------------------------------------------------------------- lifecycle
    def __enter__(self):
        if self.windows:
            self._win_enter()
        else:
            self._unix_enter()
        self.write(ENTER)
        return self

    def __exit__(self, *exc):
        self.write(LEAVE)
        if self.windows:
            self._win_exit()
        else:
            self._unix_exit()
        return False

    def write(self, s):
        sys.stdout.write(s)
        sys.stdout.flush()

    def size(self):
        sz = os.get_terminal_size()
        return sz.columns, sz.lines

    def events(self):
        raw = self._win_read() if self.windows else self._unix_read()
        evs, self._pending = parse(self._pending + raw)
        return evs

    # ------------------------------------------------------------------ unix
    def _unix_enter(self):
        if sys.platform == "win32":
            return
        import termios
        import tty
        self._fd = sys.stdin.fileno()
        self._saved = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)

    def _unix_exit(self):
        if sys.platform == "win32":
            return
        import termios
        termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)

    def _unix_read(self):
        if sys.platform == "win32":
            return ""
        import select
        out = b""
        while select.select([self._fd], [], [], 0)[0]:
            chunk = os.read(self._fd, 4096)
            if not chunk:
                break
            out += chunk
        return out.decode("utf-8", "replace")

    # --------------------------------------------------------------- windows
    def _win_enter(self):
        if sys.platform != "win32":
            return
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._k32 = k32
        self._hin = k32.GetStdHandle(-10)
        self._hout = k32.GetStdHandle(-11)
        self._in_mode = wintypes.DWORD()
        self._out_mode = wintypes.DWORD()
        k32.GetConsoleMode(self._hin, ctypes.byref(self._in_mode))
        k32.GetConsoleMode(self._hout, ctypes.byref(self._out_mode))
        ENABLE_EXTENDED_FLAGS = 0x0080        # needed to switch quick-edit off
        ENABLE_VIRTUAL_TERMINAL_INPUT = 0x0200
        ENABLE_PROCESSED_OUTPUT = 0x0001
        ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
        k32.SetConsoleMode(self._hin, ENABLE_EXTENDED_FLAGS | ENABLE_VIRTUAL_TERMINAL_INPUT)
        k32.SetConsoleMode(self._hout, self._out_mode.value | ENABLE_PROCESSED_OUTPUT
                           | ENABLE_VIRTUAL_TERMINAL_PROCESSING)

        class KEY_EVENT_RECORD(ctypes.Structure):
            _fields_ = [("bKeyDown", wintypes.BOOL), ("wRepeatCount", wintypes.WORD),
                        ("wVirtualKeyCode", wintypes.WORD), ("wVirtualScanCode", wintypes.WORD),
                        ("uChar", wintypes.WCHAR), ("dwControlKeyState", wintypes.DWORD)]

        class EVENT(ctypes.Union):
            _fields_ = [("KeyEvent", KEY_EVENT_RECORD), ("_pad", ctypes.c_byte * 16)]

        class INPUT_RECORD(ctypes.Structure):
            _fields_ = [("EventType", wintypes.WORD), ("Event", EVENT)]

        self._INPUT_RECORD = INPUT_RECORD
        self._ctypes = ctypes
        self._wintypes = wintypes

    def _win_exit(self):
        if sys.platform != "win32":
            return
        self._k32.SetConsoleMode(self._hin, self._in_mode)
        self._k32.SetConsoleMode(self._hout, self._out_mode)

    def _win_read(self):
        if sys.platform != "win32":
            return ""
        ctypes, wintypes, k32 = self._ctypes, self._wintypes, self._k32
        out = []
        while True:
            count = wintypes.DWORD()
            k32.GetNumberOfConsoleInputEvents(self._hin, ctypes.byref(count))
            if count.value == 0:
                break
            recs = (self._INPUT_RECORD * count.value)()
            got = wintypes.DWORD()
            k32.ReadConsoleInputW(self._hin, recs, count.value, ctypes.byref(got))
            for rec in recs[:got.value]:
                if rec.EventType == 0x0001:                    # KEY_EVENT
                    ke = rec.Event.KeyEvent
                    if ke.bKeyDown and ke.uChar != "\x00":
                        out.append(ke.uChar * max(1, ke.wRepeatCount))
        return "".join(out)
