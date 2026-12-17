"""
Tone Sort - notification sound classifier (Python desktop app)

Install once:   pip install numpy scipy matplotlib sounddevice soundfile
Run:            python tone_sort.py

A folder named "Notifications" is made next to this file, with sub-folders
(Messenger, Alarm, Google, Timer, Other). Put real recordings of each
notification in the matching folder (or use "Save sound clip as...").
The program learns from those saved sounds.
"""
import os, math, time, queue, threading, datetime, re
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.fft import dct
from scipy.io import wavfile
from scipy.ndimage import uniform_filter, maximum_filter, binary_closing

SR, NFFT, HOP = 16000, 1024, 256
ROOT = Path(__file__).resolve().parent / "Notifications"
DEFAULTS = ["Messenger", "Alarm", "Google", "Timer", "Other"]
EXT = {".wav", ".mp3", ".flac", ".ogg"}

# ------------------------------------------------------------------ sound processing
def to_sr(x, sr):
    if int(sr) == SR:
        return np.asarray(x, np.float32)
    g = math.gcd(int(sr), SR)
    return signal.resample_poly(x, SR // g, int(sr) // g).astype(np.float32)

def load_audio(p):
    try:
        import soundfile as sf
        x, sr = sf.read(str(p), dtype="float32", always_2d=True)
        return to_sr(x.mean(1), sr)
    except Exception:
        sr, x = wavfile.read(str(p)); x = x.astype(np.float32)
        if x.ndim > 1: x = x.mean(1)
        return to_sr(x / (np.abs(x).max() + 1e-9), sr)

def stft(x):
    return signal.stft(x, SR, nperseg=NFFT, noverlap=NFFT - HOP, window="hann")[2]

def clean(x):
    """Band-pass + spectral subtraction. Noise is learned from the quietest frames."""
    sos = signal.butter(4, [300, 6500], "band", fs=SR, output="sos")
    y = signal.sosfiltfilt(sos, x - x.mean())
    Z = stft(y); M = np.abs(Z)
    e = (M ** 2).sum(0)
    q = np.argsort(e)[:max(3, int(.25 * len(e)))]
    N = M[:, q].mean(1, keepdims=True)
    alpha = 0.3 if e[q].mean() > 0.4 * e.max() else 1.8   # no quiet part (clean file): be gentle
    G = np.clip(1 - alpha * N / (M + 1e-9), 0, 1)
    G = np.maximum(uniform_filter(G, size=(3, 5)), 0.02)
    out = signal.istft(Z * G, SR, nperseg=NFFT, noverlap=NFFT - HOP, window="hann")[1]
    out = np.pad(out, (0, max(0, len(x) - len(out))))[:len(x)]
    return (out / (np.abs(out).max() + 1e-9) * 0.9).astype(np.float32)

def melfb(n=24, lo=300, hi=6500):
    m = lambda f: 2595 * np.log10(1 + f / 700)
    pts = 700 * (10 ** (np.linspace(m(lo), m(hi), n + 2) / 2595) - 1)
    fr = np.fft.rfftfreq(NFFT, 1 / SR); fb = np.zeros((n, len(fr)))
    for i in range(n):
        a, b, c = pts[i:i + 3]
        fb[i] = np.clip(np.minimum((fr - a) / (b - a), (c - fr) / (c - b)), 0, None)
    return fb
FB = melfb()
FW = np.array([8, 2, 1, 1, 1] + [.5] * 12)

def analyze(raw):
    raw = np.asarray(raw, np.float32)[:SR * 15]
    x = raw / (np.abs(raw).max() + 1e-9)
    y = clean(x)
    M = np.abs(stft(y)); e = (M ** 2).sum(0)
    act = binary_closing(e > 0.08 * e.max(), np.ones(4))
    idx = np.flatnonzero(act)
    if idx.size == 0: idx = np.array([int(e.argmax())]); act[idx] = True
    fr = np.fft.rfftfreq(NFFT, 1 / SR); A = M[:, idx]
    dom = np.median(fr[A.argmax(0)])
    cen = np.median((fr[:, None] * A).sum(0) / (A.sum(0) + 1e-9))
    on = np.flatnonzero(act[1:] & ~act[:-1]) + 1
    if act[0]: on = np.r_[0, on]
    beeps = max(1, len(on)); dur = (idx[-1] - idx[0] + 1) * HOP / SR
    gap = float(np.diff(on).mean() * HOP / SR) if len(on) > 1 else 0.0
    E = FB @ (A ** 2); E = np.maximum(E, E.max() * 1e-3)      # ignore very weak bands: they only hold noise
    mf = dct(np.log(E), axis=0, norm="ortho")[1:13].mean(1) / 10
    F = np.r_[np.log2(dom + 1), np.log2(cen + 1), np.log2(dur), np.log2(beeps + 1), np.log2(gap + .1), mf]
    # sound fingerprint: peak map -> hashes (f1, f2, delta t)
    pk = (M == maximum_filter(M, size=(9, 3))) & (M > 0.06 * M.max()) & act[None, :]
    f, t = np.nonzero(pk); o = np.argsort(t, kind="stable"); f, t = f[o], t[o]
    if len(t) > 300:
        k = np.sort(np.argsort(M[f, t])[-300:]); f, t = f[k], t[k]
    H = {}
    for i in range(len(t)):
        for j in range(i + 1, min(i + 7, len(t))):
            dt = int(t[j] - t[i])
            if dt > 96: break
            H.setdefault((int(f[i]) // 2, int(f[j]) // 2, dt // 2), []).append(int(t[i]))
    return dict(x=x, y=y, M=M, pk=(f, t), F=F, H=H, beeps=beeps, dur=dur, gap=gap, dom=dom)

def fp_score(q, r):
    c = {}
    for h, ts in q.items():
        if h in r:
            for tq in ts:
                for tr in r[h]:
                    k = (tr - tq) // 3; c[k] = c.get(k, 0) + 1
    if not c: return 0.0
    n = min(sum(map(len, q.values())), sum(map(len, r.values())))
    return max(v + c.get(k + 1, 0) for k, v in c.items()) / max(n, 1)

def fdist(a, b):
    return float(np.sqrt((FW * (a - b) ** 2).sum()))

def guess(a):
    b, d, g = a["beeps"], a["dur"], a["gap"]
    if b >= 5 and g < 0.8: return "Alarm"
    if 2 <= b <= 5 and g >= 0.5: return "Timer"
    if d < 1.5 and b <= 2: return "Message"
    return "Other"

def similarity(a, it):
    """0 to 1: how much a sound looks like one saved sound (best of fingerprint and sound features)."""
    fp = min(1.0, 2.5 * fp_score(a["H"], it["H"]))
    ft = max(0.0, 1.0 - fdist(a["F"], it["F"]) / 2.4)
    return max(fp, ft)

def write_wav(path, x):
    x = np.asarray(x, np.float32); x = x / (np.abs(x).max() + 1e-9) * 0.9
    wavfile.write(str(path), SR, (x * 32767).astype(np.int16))

# ===== GUI =====
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, font as tkfont
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
try:
    import sounddevice as sd
except Exception:
    sd = None

APP = "Tone Sort"
SPLASH_BG = "#fde8f1"          # soft blush pink for the welcome screen
THEMES = {
    "dark": dict(BG="#000000", CARD="#0d1017", CARD2="#06080c", LINE="#1c2431", PILL="#141a24", TXT="#f3f6fb", MUTE="#8693a8",
                 SLATE="#6f7f99", CYAN="#5fd0ee", PINK="#ff2d85", PURP="#8b5cf6", BLUE="#4aa3ee",
                 MAP=["#06080c", "#2a2466", "#8b3fd0", "#ff2d85", "#ffd1e6"]),
    "light": dict(BG="#eef1f8", CARD="#ffffff", CARD2="#f3f6fc", LINE="#dbe2ef", PILL="#eef2fa", TXT="#101624", MUTE="#6b7790",
                  SLATE="#8f9bb0", CYAN="#0aa5c9", PINK="#ff2d85", PURP="#7c4dff", BLUE="#2f8fe8",
                  MAP=["#f7f4ff", "#cdb8ff", "#a56bf0", "#ff2d85", "#6d0a3d"]),
}
THEME = "dark"

def set_theme(name):
    global THEME, BG, CARD, CARD2, LINE, PILL, TXT, MUTE, SLATE, CYAN, PINK, PURP, BLUE, GRAD, NEON
    THEME = name; t = THEMES[name]
    BG, CARD, CARD2, LINE, PILL = t["BG"], t["CARD"], t["CARD2"], t["LINE"], t["PILL"]
    TXT, MUTE, SLATE, CYAN, PINK, PURP, BLUE = t["TXT"], t["MUTE"], t["SLATE"], t["CYAN"], t["PINK"], t["PURP"], t["BLUE"]
    GRAD = [BLUE, PURP, PINK]; NEON = LinearSegmentedColormap.from_list("neon", t["MAP"])

set_theme("dark")
BLKSEC = 0.032                 # one block of microphone audio = 32 ms
FONT = "Segoe UI"
FONTDIR = Path(__file__).resolve().parent / "fonts"
ROUNDED = ("Varela Round", "Nunito", "Quicksand", "Comfortaa", "M PLUS Rounded 1c", "SF Pro Rounded",
           "Arial Rounded MT Bold", "Segoe UI", "Helvetica Neue", "Arial")

def blend(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]; b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(p + (q - p) * t) for p, q in zip(a, b))

def grad_at(stops, t):
    t = min(max(t, 0), 1) * (len(stops) - 1); i = min(int(t), len(stops) - 2)
    return blend(stops[i], stops[i + 1], t - i)

def load_fonts():
    """Use the rounded font from the 'fonts' folder (Windows loads it by itself)."""
    files = list(FONTDIR.glob("*.ttf")) if FONTDIR.exists() else []
    if os.name == "nt":
        try:
            import ctypes
            for f in files: ctypes.windll.gdi32.AddFontResourceExW(str(f), 0x10, 0)
        except Exception: pass
    try:
        from matplotlib import font_manager
        for f in files: font_manager.fontManager.addfont(str(f))
    except Exception: pass

def pick_font(root):
    have = set(tkfont.families(root))
    return next((f for f in ROUNDED if f in have), "Helvetica")

def disc(cv, cx, cy, R, bg=None, a=1.0):
    """Glowing record-style logo: blue -> purple -> pink rings with a hole."""
    bg = bg or BG; n = 40
    for i in range(n):
        t = i / (n - 1); r = R * (1 - t * .8); col = blend(bg, grad_at(GRAD, t), a)
        cv.create_oval(cx - r, cy - r, cx + r, cy + r, fill=col, outline=col)
    h = R * .2; hole = blend(bg, CARD2, a)
    cv.create_oval(cx - h, cy - h, cx + h, cy + h, fill=hole, outline=hole)
    d = R * .06; dot = blend(bg, "#ffffff", a)
    cv.create_oval(cx - d, cy - d, cx + d, cy + d, fill=dot, outline=dot)

class Pill(tk.Canvas):
    """Rounded button. kind: 'grad' (blue-purple-pink), 'pink', or 'dark'."""
    def __init__(s, parent, text, cmd=None, kind="dark", h=38, size=10, px=18):
        s.text, s.cmd, s.kind, s.hover, s.h, s.px, s.fnt = text, cmd, kind, False, h, px, (FONT, size, "bold")
        super().__init__(parent, height=h, bg=parent["bg"], highlightthickness=0, cursor="hand2" if cmd else "arrow")
        s.bind("<Enter>", lambda e: s.hv(True)); s.bind("<Leave>", lambda e: s.hv(False))
        s.bind("<Button-1>", lambda e: s.cmd() if s.cmd else None); s.render()
    def hv(s, v): s.hover = v and s.cmd is not None; s.render()
    def restyle(s, text=None, kind=None):
        if text is not None: s.text = text
        if kind is not None: s.kind = kind
        s.render()
    def shape(s, w, h, fill, inset=0):
        r = (h - 2 * inset) / 2
        s.create_oval(inset, inset, inset + 2 * r, h - inset, fill=fill, outline=fill)
        s.create_oval(w - inset - 2 * r, inset, w - inset, h - inset, fill=fill, outline=fill)
        s.create_rectangle(inset + r, inset, w - inset - r, h - inset, fill=fill, outline=fill)
    def render(s):
        s.delete("all"); h = s.h; w = tkfont.Font(font=s.fnt).measure(s.text) + 2 * s.px
        tk.Canvas.configure(s, width=w)
        lift = lambda c: blend(c, "#ffffff", .2) if s.hover else c
        if s.kind == "grad":
            c0, c1 = lift(grad_at(GRAD, 0)), lift(grad_at(GRAD, 1))
            s.create_oval(0, 0, h, h, fill=c0, outline=c0); s.create_oval(w - h, 0, w, h, fill=c1, outline=c1)
            for x in range(int(h / 2), int(w - h / 2)): s.create_line(x, 0, x, h, fill=lift(grad_at(GRAD, x / w)))
            fg = "#ffffff"
        elif s.kind == "pink": s.shape(w, h, lift(PINK)); fg = "#ffffff"
        else: s.shape(w, h, CYAN if s.hover else LINE); s.shape(w, h, PILL, 1); fg = TXT
        s.create_text(w / 2, h / 2, text=s.text, fill=fg, font=s.fnt)

class Slider(tk.Canvas):
    """Rounded neon slider. Calls on(value) while you drag."""
    def __init__(s, parent, lo, hi, val, step, on, h=22):
        s.lo, s.hi, s.v, s.step, s.on = lo, hi, val, step, on
        super().__init__(parent, height=h, bg=parent["bg"], highlightthickness=0, cursor="hand2")
        s.bind("<Configure>", lambda e: s.render()); s.bind("<Button-1>", s.pick); s.bind("<B1-Motion>", s.pick)
    def pick(s, e):
        w = max(1, s.winfo_width() - 22); t = min(max((e.x - 11) / w, 0), 1)
        v = round((s.lo + t * (s.hi - s.lo)) / s.step) * s.step
        s.v = min(max(v, s.lo), s.hi); s.render(); s.on(s.v)
    def render(s):
        s.delete("all"); w, cy = s.winfo_width(), int(s["height"]) // 2; span = max(1, w - 22)
        x = 11 + (s.v - s.lo) / (s.hi - s.lo) * span
        s.create_line(11, cy, w - 11, cy, fill=LINE, width=6, capstyle="round")
        s.create_oval(8, cy - 3, 14, cy + 3, fill=grad_at(GRAD, 0), outline="")
        for i in range(11, int(x), 2): s.create_line(i, cy, i + 2, cy, fill=grad_at(GRAD, (i - 11) / span), width=6)
        s.create_oval(x - 9, cy - 9, x + 9, cy + 9, fill="#ffffff", outline=PINK, width=3)

class Card(tk.Frame):
    """Rounded dark panel. Put widgets in card.inner."""
    def __init__(s, parent, fit=True, pad=14, fill=None, r=22, width=None):
        super().__init__(parent, bg=parent["bg"]); s.fit, s.pad, s.fill, s.r = fit, pad, fill or CARD, r
        s.cv = tk.Canvas(s, bg=parent["bg"], highlightthickness=0, height=40, **({"width": width} if width else {}))
        s.cv.pack(fill="both", expand=True)
        s.inner = tk.Frame(s.cv, bg=s.fill); s.win = s.cv.create_window(pad, pad, window=s.inner, anchor="nw")
        s.cv.bind("<Configure>", s.redraw)
        if fit: s.inner.bind("<Configure>", lambda e: s.cv.configure(height=e.height + 2 * pad))
    def redraw(s, e):
        s.cv.delete("bg"); x1, y1, r = e.width - 1, e.height - 1, s.r
        pts = [1 + r, 1, x1 - r, 1, x1, 1, x1, 1 + r, x1, y1 - r, x1, y1, x1 - r, y1, 1 + r, y1, 1, y1, 1, y1 - r, 1, 1 + r, 1, 1]
        s.cv.create_polygon(pts, smooth=True, fill=s.fill, outline=LINE, tags="bg"); s.cv.tag_lower("bg")
        s.cv.itemconfigure(s.win, width=e.width - 2 * s.pad, **({} if s.fit else {"height": e.height - 2 * s.pad}))

def cap(parent, text, bg=None):
    return tk.Label(parent, text=text, font=(FONT, 8, "bold"), bg=bg or CARD, fg=CYAN)

class App:
    def __init__(s):
        global FONT
        ROOT.mkdir(exist_ok=True)
        for d in DEFAULTS: (ROOT / d).mkdir(exist_ok=True)
        load_fonts()
        s.root = tk.Tk(); s.root.title(APP); s.root.configure(bg=BG); s.root.minsize(1000, 640)
        try: s.root.state("zoomed")                                   # fill the whole screen
        except tk.TclError:
            try: s.root.attributes("-zoomed", True)
            except tk.TclError: s.root.geometry("%dx%d+0+0" % (s.root.winfo_screenwidth(), s.root.winfo_screenheight() - 80))
        s.full = False; s.root.bind("<F11>", s.toggle_full); s.root.bind("<Escape>", lambda e: s.toggle_full(off=True))
        FONT = pick_font(s.root); matplotlib.rcParams["font.sans-serif"] = [FONT, "DejaVu Sans"]; matplotlib.rcParams["font.family"] = "sans-serif"
        s.apply_style()
        s.lib, s.cur, s.stream, s.mic_on, s.in_sr, s.view = [], None, None, False, SR, None
        s.q, s.out, s.blocks = queue.Queue(), queue.Queue(), []
        s.sens, s.win, s.thr = 12.0, 3.0, .55       # the three sliders
        s.nf, s.loud, s.dirty, s.busy, s.last, s.state = None, 0, False, False, 0.0, ""
        s.root.protocol("WM_DELETE_WINDOW", s.close); s.root.update_idletasks(); s.splash(0)

    def apply_style(s):
        st = ttk.Style(s.root); st.theme_use("clam")
        st.configure("TCombobox", fieldbackground=CARD2, background=CARD2, foreground=TXT, arrowcolor=CYAN, bordercolor=LINE, lightcolor=CARD2, darkcolor=CARD2)
        st.map("TCombobox", fieldbackground=[("readonly", CARD2)], foreground=[("readonly", TXT)], selectbackground=[("readonly", CARD2)], selectforeground=[("readonly", TXT)])
        st.configure("TEntry", fieldbackground=CARD2, foreground=TXT, insertcolor=TXT, bordercolor=LINE, lightcolor=CARD2, darkcolor=CARD2)
        for k, v in (("background", CARD2), ("foreground", TXT), ("selectBackground", PINK)): s.root.option_add("*TCombobox*Listbox." + k, v)

    # ---- light / dark mode button
    def toggle_theme(s):
        set_theme("light" if THEME == "dark" else "dark"); s.root.configure(bg=BG); s.apply_style()
        s.main.destroy(); s.build()

    def toggle_full(s, e=None, off=False):
        s.full = False if off else not s.full; s.root.attributes("-fullscreen", s.full)

    def close(s):
        try:
            if s.stream: s.stream.stop(); s.stream.close()
        except Exception: pass
        s.root.destroy()

    # ---- Welcome screen that fades in and out
    def splash(s, n):
        N = 90; SB = SPLASH_BG
        if n == 0: s.sp = tk.Canvas(s.root, bg=SB, highlightthickness=0); s.sp.place(relwidth=1, relheight=1); s.root.update_idletasks()
        cv = s.sp; cv.delete("all"); a = min(1, n / 28, (N - n) / 28)
        cx, cy = (cv.winfo_width() or 1240) // 2, (cv.winfo_height() or 840) // 2 - 80
        disc(cv, cx, cy, 80 + 8 * a, bg=SB, a=a)
        cv.create_text(cx, cy + 135, text="WELCOME TO", font=(FONT, 12, "bold"), fill=blend(SB, "#d81b72", a))
        cv.create_text(cx, cy + 190, text="Tone Sort", font=(FONT, 48, "bold"), fill=blend(SB, "#3b1530", a))
        cv.create_text(cx, cy + 245, text="Listen.  Filter.  Identify.", font=(FONT, 15), fill=blend(SB, "#9a6a82", a))
        bw, x0, y = 260, cx - 130, cy + 295
        cv.create_line(x0, y, x0 + bw, y, fill=blend(SB, "#f4c4d8", a), width=4, capstyle="round")
        for x in range(int(bw * n / N)): cv.create_line(x0 + x, y - 2, x0 + x, y + 2, fill=blend(SB, grad_at(GRAD, x / bw), a))
        if n < N: s.root.after(30, s.splash, n + 1)
        else: s.sp.destroy(); s.build()

    def slider_cell(s, parent, r, c, title, hint, lo, hi, val, step, fmt, setter):
        f = tk.Frame(parent, bg=CARD); f.grid(row=r, column=c, sticky="ew", padx=(0 if c == 0 else 14, 0), pady=(0, 4))
        top = tk.Frame(f, bg=CARD); top.pack(fill="x")
        tk.Label(top, text=title, font=(FONT, 9, "bold"), bg=CARD, fg=TXT).pack(side="left")
        vl = tk.Label(top, text=fmt(val), font=(FONT, 9, "bold"), bg=CARD, fg=CYAN); vl.pack(side="right")
        def on(v): setter(v); vl.config(text=fmt(v))
        Slider(f, lo, hi, val, step, on).pack(fill="x", pady=(1, 0))
        hl = tk.Label(f, text=hint, font=(FONT, 8), bg=CARD, fg=MUTE, anchor="nw", justify="left"); hl.pack(fill="x")
        hl.bind("<Configure>", lambda e: hl.config(wraplength=max(120, e.width - 4)))

    def build(s):
        m = s.main = tk.Frame(s.root, bg=BG); m.pack(fill="both", expand=True, padx=14, pady=10)
        m.grid_columnconfigure(0, weight=3, minsize=700); m.grid_columnconfigure(1, weight=2, minsize=360); m.grid_rowconfigure(2, weight=1)
        hd = tk.Frame(m, bg=BG); hd.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        lg = tk.Canvas(hd, width=46, height=46, bg=BG, highlightthickness=0); lg.pack(side="left"); disc(lg, 23, 23, 21)
        tf = tk.Frame(hd, bg=BG); tf.pack(side="left", padx=12)
        tk.Label(tf, text="Tone Sort", font=(FONT, 20, "bold"), bg=BG, fg=TXT).pack(anchor="w")
        cap(tf, "NOTIFICATION CLASSIFIER", BG).pack(anchor="w")
        s.badge = Pill(hd, "LISTENING" if s.mic_on else "MIC OFF", None, "pink" if s.mic_on else "dark", h=30, size=9, px=16); s.badge.pack(side="right")
        s.theme_btn = Pill(hd, "Light mode" if THEME == "dark" else "Dark mode", s.toggle_theme, "dark", h=30, size=9, px=16); s.theme_btn.pack(side="right", padx=(0, 8))

        # controls (left)
        cc = Card(m); cc.grid(row=1, column=0, sticky="nsew", padx=(0, 7), pady=(0, 10)); ci = cc.inner
        cap(ci, "CONTROLS").pack(anchor="w")
        r1 = tk.Frame(ci, bg=CARD); r1.pack(fill="x", pady=(8, 0))
        s.mic_btn = Pill(r1, "Microphone: ON" if s.mic_on else "Microphone: OFF", s.toggle_mic, "pink" if s.mic_on else "grad", h=40); s.mic_btn.pack(side="left")
        s.meter = tk.Canvas(r1, width=100, height=12, bg=CARD, highlightthickness=0); s.meter.pack(side="left", padx=14); s.set_level(0)
        for t, c in (("Upload sound file", s.upload), ("Save sound clip as...", s.save_dialog)):
            Pill(r1, t, c, "dark", h=40, px=15).pack(side="left", padx=(0, 7))
        r2 = tk.Frame(ci, bg=CARD); r2.pack(fill="x", pady=(8, 10))
        for t, c in (("Play original", lambda: s.play("x")), ("Play filtered", lambda: s.play("y")), ("Stop", s.stop)):
            Pill(r2, t, c, "dark", h=40, px=15).pack(side="left", padx=(0, 7))
        sl = tk.Frame(ci, bg=CARD); sl.pack(fill="x")
        for i in range(3): sl.grid_columnconfigure(i, weight=1, uniform="c")
        s.slider_cell(sl, 0, 0, "Detection Sensitivity", "dB above the background noise. Lower = hears quieter sounds.",
                      3, 30, s.sens, 1, lambda v: f"{v:.0f} dB", lambda v: setattr(s, "sens", v))
        s.slider_cell(sl, 0, 1, "Listen Window", "Seconds of recent sound checked each time.",
                      1, 8, s.win, .5, lambda v: f"{v:.1f} s", lambda v: setattr(s, "win", v))
        s.slider_cell(sl, 0, 2, "Match Threshold", "Higher = stricter. Lower = easier to match a saved sound.",
                      .1, .95, s.thr, .05, lambda v: f"{v:.2f}", lambda v: setattr(s, "thr", v))

        # result (right, beside the controls)
        rc = Card(m); rc.grid(row=1, column=1, sticky="nsew", padx=(7, 0), pady=(0, 10)); top = tk.Frame(rc.inner, bg=CARD); top.pack(fill="x")
        cap(top, "DETECTED NOTIFICATION").pack(side="left")
        s.tag = Pill(top, "WAITING", None, "dark", h=26, size=8, px=14); s.tag.pack(side="right")
        s.res = tk.Label(rc.inner, text="Ready to listen", font=(FONT, 30, "bold"), bg=CARD, fg=TXT, anchor="w", justify="left"); s.res.pack(fill="x", pady=(8, 0))
        s.sub = tk.Label(rc.inner, text="Turn the microphone on and play a notification sound. The result shows live. You can also upload a sound file.",
                         font=(FONT, 10), bg=CARD, fg=MUTE, anchor="nw", justify="left"); s.sub.pack(fill="x", pady=(4, 0))
        for w in (s.res, s.sub): w.bind("<Configure>", lambda e, w=w: w.config(wraplength=max(200, e.width - 6)))

        # graphs
        pc = Card(m, fit=False, pad=12); pc.grid(row=2, column=0, columnspan=2, sticky="nsew"); cap(pc.inner, "SIGNAL ANALYSIS").pack(anchor="w")
        try: s.fig = Figure(figsize=(11, 5), facecolor=CARD, layout="constrained")
        except TypeError: s.fig = Figure(figsize=(11, 5), facecolor=CARD, constrained_layout=True)
        s.axs = s.fig.subplots(2, 2)
        s.cv = FigureCanvasTkAgg(s.fig, pc.inner); s.cv.get_tk_widget().configure(bg=CARD, highlightthickness=0)
        s.cv.get_tk_widget().pack(fill="both", expand=True, pady=(4, 0))
        s.status = tk.StringVar(value=s.status.get() if hasattr(s, "status") else "Loading saved sounds...")
        tk.Label(m, textvariable=s.status, font=(FONT, 9), bg=BG, fg=MUTE, anchor="w").grid(row=3, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        if s.view:
            v = s.view; s.res.config(text=v["res"], fg=CYAN if "(guess)" in v["res"] else TXT); s.sub.config(text=v["sub"]); s.tag.restyle(v["tag"], v["kind"])
        s.draw(s.cur)
        if not hasattr(s, "started"): s.started = True; s.root.after(50, s.load_lib); s.root.after(30, s.poll)

    def load_lib(s):
        s.lib = []
        for d in sorted(p for p in ROOT.iterdir() if p.is_dir()):
            for f in sorted(d.iterdir()):
                if f.suffix.lower() in EXT:
                    try: a = analyze(load_audio(f)); s.lib.append(dict(cls=d.name, name=f.name, F=a["F"], H=a["H"]))
                    except Exception: pass
        s.status.set(f"{len(s.lib)} saved sound(s) loaded from {ROOT}")

    def set_level(s, r):
        v = min(1.0, r * 6); c = s.meter; c.delete("all")
        c.create_line(6, 6, 94, 6, fill=LINE, width=8, capstyle="round")
        if v > .02: c.create_line(6, 6, 6 + 88 * v, 6, fill=grad_at(GRAD, v), width=8, capstyle="round")

    # ---- Microphone ON = live listening, OFF = stop
    def reset_live(s): s.blocks, s.nf, s.loud, s.dirty, s.state = [], None, 0, False, ""

    def toggle_mic(s):
        if s.mic_on: return s.stop_mic()
        if sd is None: return messagebox.showerror(APP, "Install it first:  pip install sounddevice")
        try:
            try: s.in_sr = SR; s.stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=int(SR * BLKSEC), callback=s.cb)
            except Exception:
                s.in_sr = int(sd.query_devices(None, "input")["default_samplerate"])
                s.stream = sd.InputStream(samplerate=s.in_sr, channels=1, dtype="float32", blocksize=int(s.in_sr * BLKSEC), callback=s.cb)
            s.stream.start()
        except Exception as e: return messagebox.showerror(APP, str(e))
        s.reset_live(); s.q = queue.Queue(); s.mic_on = True
        s.mic_btn.restyle("Microphone: ON", "pink"); s.badge.restyle("LISTENING", "pink")

    def stop_mic(s):
        s.stream.stop(); s.stream.close(); s.stream = None; s.mic_on = False
        s.mic_btn.restyle("Microphone: OFF", "grad"); s.badge.restyle("MIC OFF", "dark"); s.set_level(0)
        s.status.set("Microphone is off. The last result stays on screen.")

    def cb(s, data, frames, tm, st): s.q.put(data[:, 0].copy())

    # ---- Live engine: runs every 30 ms
    def poll(s):
        try:
            while True:
                b = s.q.get_nowait()
                if s.mic_on: s.feed(b)
        except queue.Empty: pass
        try:
            while True: s.got(s.out.get_nowait())
        except queue.Empty: pass
        if s.mic_on: s.tick()
        s.root.after(30, s.poll)

    def feed(s, b):
        r = float(np.sqrt(np.mean(b ** 2))); s.set_level(r)
        if s.nf is None: s.nf = max(r, 1e-4)
        if r < s.nf: s.nf += .1 * (r - s.nf); s.loud = 0                      # background noise level follows the quiet parts
        elif r < 2.5 * s.nf: s.nf += .01 * (r - s.nf); s.loud = 0
        else:
            s.loud += 1
            if s.loud > 600: s.nf += .02 * (r - s.nf)
        if r > max(.004, s.nf * 10 ** (s.sens / 20)): s.dirty = True            # louder than noise + sensitivity: a sound is here
        s.blocks.append(b); n = int(s.win / BLKSEC) + 2
        if len(s.blocks) > n: del s.blocks[:len(s.blocks) - n]

    def tick(s):
        now = time.time()
        if s.dirty and not s.busy and now - s.last >= .5 and len(s.blocks) * BLKSEC >= .5:
            s.dirty, s.busy, s.last = False, True, now; s.setstate("work", "Sound detected, analyzing live...")
            threading.Thread(target=s.work, args=(to_sr(np.concatenate(s.blocks), s.in_sr), s.thr), daemon=True).start()
        elif not s.dirty and not s.busy and s.state != "idle":
            s.setstate("idle", "Listening... play a notification sound near the microphone.")
            s.tag.restyle("LAST RESULT" if s.view else "LISTENING", "dark")

    def setstate(s, name, msg): s.state = name; s.status.set(msg)

    def work(s, x, thr):
        try: a = analyze(x); s.out.put((a, s.classify(a, thr)))
        except Exception as e: s.out.put(e)

    def got(s, item):
        s.busy = False
        if isinstance(item, Exception): return s.status.set("Analysis problem: " + str(item))
        s.apply(item[0], item[1], "Live"); s.state = "result"

    # ---- Upload a file (instant result)
    def upload(s):
        if s.mic_on: return messagebox.showinfo(APP, "Turn the microphone off first.")
        p = filedialog.askopenfilename(title="Choose a sound file", filetypes=[("Audio", "*.wav *.mp3 *.flac *.ogg"), ("All", "*.*")])
        if not p: return
        try: x = load_audio(p)
        except Exception as e: return messagebox.showerror(APP, f"Could not read this file.\n{e}\nTry a WAV file.")
        s.status.set("Analyzing..."); s.root.update_idletasks(); a = analyze(x); s.apply(a, s.classify(a, s.thr), Path(p).name)

    def apply(s, a, res, src):
        label, why = res; guessed = "(guess)" in label; a["src"] = src; s.cur = a
        s.res.config(text=label, fg=CYAN if guessed else TXT); s.sub.config(text=why)
        s.tag.restyle("GUESS" if guessed else "MATCH", "dark" if guessed else "pink"); s.draw(a)
        s.view = dict(res=label, sub=why, tag="GUESS" if guessed else "MATCH", kind="dark" if guessed else "pink"); s.status.set(f"Result updated ({src}).")

    def classify(s, a, thr):
        info = f"Beeps: {a['beeps']}   |   Length: {a['dur']:.2f} s   |   Main pitch: {a['dom']:.0f} Hz"
        if s.lib:
            best, it = max(((similarity(a, it), it) for it in s.lib), key=lambda z: z[0])
            if best >= thr: return it["cls"], f"Matches saved sound '{it['name']}'.  Similarity {best:.2f} (needs {thr:.2f})\n{info}"
            extra = f"Closest saved sound scored {best:.2f}, but {thr:.2f} is needed."
        else: extra = "No saved sounds yet."
        return f"{guess(a)} (guess)", f"{extra} This is a guess from the beep pattern.\n{info}\nSave the clip in a folder to teach Tone Sort."

    def draw(s, a):
        ax = s.axs
        for z in ax.flat:
            z.clear(); z.set_facecolor(CARD2); z.tick_params(colors=MUTE, labelsize=7)
            for sp in z.spines.values(): sp.set_color(LINE)
        for z, t in zip(ax.flat, ("ORIGINAL AUDIO SIGNAL", "FILTERED SIGNAL", "SOUND FINGERPRINT", "FREQUENCY SPECTRUM")):
            z.set_title(t, color=CYAN, fontsize=8, fontweight="bold", loc="left", pad=6)
            if a is None: z.text(.5, .5, "No sound yet", transform=z.transAxes, ha="center", color=MUTE, fontsize=10)
        if a is not None:
            T = len(a["x"]) / SR; t = np.arange(len(a["x"])) / SR; lab = dict(color=MUTE, fontsize=7)
            ax[0, 0].plot(t, a["x"], lw=.6, color=SLATE); ax[0, 1].plot(t, a["y"], lw=.6, color=CYAN)
            for z in (ax[0, 0], ax[0, 1]): z.set_ylim(-1, 1); z.set_xlabel("seconds", **lab)
            db = 20 * np.log10(a["M"] + 1e-6)
            ax[1, 0].imshow(db, origin="lower", aspect="auto", extent=[0, T, 0, SR / 2], cmap=NEON, vmin=db.max() - 70)
            ax[1, 0].scatter(a["pk"][1] * HOP / SR, a["pk"][0] * SR / NFFT, s=8, c=CYAN); ax[1, 0].set_ylabel("Hz", **lab)
            for sig, c, n in ((a["x"], SLATE, "original"), (a["y"], PINK, "filtered")):
                f, P = signal.welch(sig, SR, nperseg=1024); ax[1, 1].plot(f, 10 * np.log10(P + 1e-12), color=c, lw=1.1, label=n)
            ax[1, 1].legend(facecolor=CARD2, edgecolor=LINE, labelcolor=TXT, fontsize=7); ax[1, 1].set_xlabel("Hz", **lab); ax[1, 1].set_ylabel("dB", **lab)
        s.cv.draw_idle()

    # ---- playback
    def play(s, key):
        if s.cur is None: return messagebox.showinfo(APP, "Record, test or upload a sound first.")
        if sd is None: return messagebox.showerror(APP, "Install it first:  pip install sounddevice")
        if s.mic_on: return messagebox.showinfo(APP, "Turn the microphone off first, or it will record the playback.")
        try: sd.stop(); sd.play(s.cur[key] * (0.9 if key == "x" else 1.0), SR)
        except Exception as e: messagebox.showerror(APP, str(e))

    def stop(s):
        if sd is not None: sd.stop()

    # ---- Save the last sound clip into a folder, with a new name
    def save_dialog(s):
        if s.cur is None: return messagebox.showinfo(APP, "Record, test or upload a sound first.")
        w = tk.Toplevel(s.root); w.title("Save sound clip as"); w.configure(bg=BG); w.resizable(False, False); w.grab_set()
        c = Card(w, pad=22, width=420); c.pack(padx=16, pady=16); f = c.inner
        folders = sorted(p.name for p in ROOT.iterdir() if p.is_dir())
        cap(f, "FOLDER  (pick one, or type a new name)").pack(anchor="w")
        cb = ttk.Combobox(f, values=folders, width=40, font=(FONT, 10)); cb.pack(anchor="w", pady=(4, 12), ipady=3)
        g = s.res.cget("text").split(" (")[0]; cb.set(g if g in folders else folders[0] if folders else "Other")
        cap(f, "FILE NAME").pack(anchor="w")
        en = ttk.Entry(f, width=43, font=(FONT, 10)); en.pack(anchor="w", pady=(4, 16), ipady=3)
        en.insert(0, "clip_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
        def ok():
            bad = r'[\\/:*?"<>|]'
            d = re.sub(bad, "", cb.get()).strip() or "Other"; n = re.sub(bad, "", en.get()).strip() or "clip"
            n = n[:-4] if n.lower().endswith(".wav") else n
            (ROOT / d).mkdir(exist_ok=True); p = ROOT / d / (n + ".wav"); i = 2
            while p.exists(): p = ROOT / d / f"{n}_{i}.wav"; i += 1
            write_wav(p, s.cur["x"]); s.lib.append(dict(cls=d, name=p.name, F=s.cur["F"], H=s.cur["H"]))
            s.status.set(f"Saved: {p}"); w.destroy()
        row = tk.Frame(f, bg=CARD); row.pack(anchor="w")
        Pill(row, "Save", ok, "grad").pack(side="left"); Pill(row, "Cancel", w.destroy, "dark").pack(side="left", padx=8)

    def run(s): s.root.mainloop()

if __name__ == "__main__":
    App().run()
