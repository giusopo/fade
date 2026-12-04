"""Disegno delle figure con matplotlib, nello stile delle figure del reverse engineering:
font DejaVu Sans, tratto nero #111111, sfondo bianco, 220 dpi.

Le coordinate sono in pollici, con l'origine in alto a sinistra e y verso il basso, come le
disposizioni calcolate da stratificato.py e attivita.py; la conversione per matplotlib e' fatta
dalla classe Tela. Per ogni elemento c'e' una funzione misura_*() che ne restituisce larghezza e
altezza (serve per disporre gli elementi prima di disegnarli) e una funzione che lo disegna dato
il centro (cx, cy).
"""
from __future__ import annotations

import textwrap

import matplotlib

matplotlib.use("Agg")  # disegno su file, senza finestra
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402

INK = "#111111"      # tratto e testo
GREY = "#6B7280"     # testo secondario, bordi dei riquadri di gruppo
CHIARO = "#9CA3AF"   # operazioni non raggiungibili
FILL = "#F3F4F7"     # riempimento chiaro (package, archivi)
FONT = "DejaVu Sans"
LW = 1.1             # spessore delle linee
FS = 9.5             # dimensione di base del testo (punti)
DPI = 220
INTERLINEA = 1.3     # distanza tra righe di testo, in multipli della dimensione del carattere

_misure = {}


def larghezza(s: str, fs: float = FS, weight: str = "normal") -> float:
    """Larghezza in pollici del testo `s` (la riga piu' lunga, se ci sono piu' righe)."""
    righe = [r for r in str(s).split("\n") if r.strip()]
    if not righe:
        return 0.0
    out = 0.0
    for r in righe:
        k = (r, fs, weight)
        if k not in _misure:
            prop = FontProperties(family=FONT, weight=weight)
            _misure[k] = TextPath((0, 0), r, size=fs, prop=prop).get_extents().width / 72
        out = max(out, _misure[k])
    return out


def riga(fs: float) -> float:
    """Altezza in pollici di una riga di testo."""
    return fs / 72 * INTERLINEA


def a_capo(testo: str, caratteri: int, rientro: str = "") -> list[str]:
    """Spezza un testo in righe di al massimo `caratteri` caratteri (le righe successive rientrano)."""
    return textwrap.wrap(testo, caratteri, subsequent_indent=rientro, break_long_words=True,
                         break_on_hyphens=False) or [""]


# ---------------------------------------------------------------------------------------------
# Tela
# ---------------------------------------------------------------------------------------------
class Tela:
    """Figura di w x h pollici (piu' un margine) con coordinate dall'alto a sinistra."""

    def __init__(self, w: float, h: float, margine: float = 0.15):
        self.m = margine
        self.W, self.H = w + 2 * margine, h + 2 * margine
        self.fig = plt.figure(figsize=(self.W, self.H))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, self.W)
        self.ax.set_ylim(0, self.H)
        self.ax.set_aspect("equal")
        self.ax.axis("off")

    def p(self, x, y):
        return x + self.m, self.H - (y + self.m)

    def testo(self, x, y, s, fs=FS, ha="center", va="center", weight="normal", style="normal", color=INK,
              sfondo=False, allinea=None, z=6):
        """Testo (anche su piu' righe); sfondo=True mette un fondo bianco sotto il testo, per le
        etichette che stanno sopra una linea."""
        X, Y = self.p(x, y)
        self.ax.text(X, Y, s, fontsize=fs, ha=ha, va=va, fontweight=weight, fontstyle=style, color=color,
                     family=FONT, linespacing=INTERLINEA, zorder=z, multialignment=allinea or ha,
                     bbox=dict(fc="white", ec="none", pad=1.0) if sfondo else None)

    def rettangolo(self, x0, y0, w, h, fc="white", ec=INK, lw=LW, ls="-", raggio=0.0, z=3):
        X, Y = self.p(x0, y0 + h)
        if raggio:
            self.ax.add_patch(FancyBboxPatch((X, Y), w, h, boxstyle=f"round,pad=0,rounding_size={raggio}",
                                             fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
        else:
            self.ax.add_patch(Rectangle((X, Y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))

    def poligono(self, punti, fc="white", ec=INK, lw=LW, z=3):
        self.ax.add_patch(Polygon([self.p(x, y) for x, y in punti], closed=True, fc=fc, ec=ec, lw=lw, zorder=z))

    def cerchio(self, x, y, r, fc, ec=INK, lw=LW, z=3):
        self.ax.add_patch(Circle(self.p(x, y), r, fc=fc, ec=ec, lw=lw, zorder=z))

    def linea(self, punti, lw=LW, color=INK, tratteggio=False, z=2):
        xs, ys = zip(*[self.p(x, y) for x, y in punti])
        self.ax.plot(xs, ys, color=color, lw=lw, ls=(0, (5, 3)) if tratteggio else "-", zorder=z,
                     solid_capstyle="butt", solid_joinstyle="miter")

    def freccia(self, punti, punta="piena", tratteggio=False, lw=LW, z=2):
        """Spezzata con la punta sull'ultimo punto: "piena" (flusso, chiamata) o "aperta"
        (dipendenza UML). La punta e' sempre a tratto continuo, anche se la linea e' tratteggiata."""
        punti = [p for i, p in enumerate(punti) if i == 0 or p != punti[i - 1]]
        if len(punti) < 2:
            return
        self.linea(punti, lw=lw, tratteggio=tratteggio, z=z)
        (x1, y1), (x2, y2) = punti[-2], punti[-1]
        lung = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5 or 1
        inizio = (x2 - (x2 - x1) / lung * 0.03, y2 - (y2 - y1) / lung * 0.03)
        stile = "-|>" if punta == "piena" else "->"
        self.ax.add_patch(FancyArrowPatch(self.p(*inizio), self.p(x2, y2), arrowstyle=stile,
                                          mutation_scale=10 if punta == "piena" else 12, color=INK, lw=lw,
                                          shrinkA=0, shrinkB=0, zorder=z))

    def salva(self, percorso, margine_px=30):
        """Salva in PNG a 220 dpi e taglia i bordi bianchi, lasciando `margine_px` pixel."""
        self.fig.savefig(percorso, dpi=DPI, facecolor="white")
        plt.close(self.fig)
        import numpy as np
        from PIL import Image
        im = Image.open(percorso).convert("RGB")
        a = np.asarray(im)
        ys, xs = np.nonzero((a < 245).any(axis=2))
        box = (max(xs.min() - margine_px, 0), max(ys.min() - margine_px, 0),
               min(xs.max() + margine_px, im.width), min(ys.max() + margine_px, im.height))
        im.crop(box).save(percorso, optimize=True, dpi=(DPI, DPI))


# ---------------------------------------------------------------------------------------------
# Etichette degli archi
# ---------------------------------------------------------------------------------------------
FS_ARCO = 8.0


def misura_etichetta(testo: str, fs: float = FS_ARCO):
    righe = testo.split("\n")
    return larghezza(testo, fs) + 0.08, len(righe) * riga(fs) + 0.04


def etichetta(t: Tela, cx, cy, testo, fs: float = FS_ARCO):
    """Etichetta di un arco, centrata sulla linea, con fondo bianco."""
    t.testo(cx, cy, testo, fs, sfondo=True)


# ---------------------------------------------------------------------------------------------
# Activity diagram
# ---------------------------------------------------------------------------------------------
FS_CODICE = 8.0
RAGGIO_AZIONE = 0.09


def misura_azione(righe: list[str], fs: float = FS_CODICE):
    return larghezza("\n".join(righe), fs) + 0.26, len(righe) * riga(fs) + 0.2


def azione(t: Tela, cx, cy, w, h, righe: list[str], fs: float = FS_CODICE):
    """Azione: rettangolo con angoli arrotondati; il testo e' un blocco centrato con le righe
    allineate a sinistra (codice)."""
    t.rettangolo(cx - w / 2, cy - h / 2, w, h, raggio=RAGGIO_AZIONE)
    t.testo(cx, cy, "\n".join(righe), fs, allinea="left")


def misura_oggetto(testo: str, fs: float = FS_CODICE):
    return larghezza(testo, fs) + 0.24, riga(fs) + 0.14


def oggetto(t: Tela, cx, cy, w, h, testo, fs: float = FS_CODICE):
    """Nodo oggetto (un file letto o scritto): rettangolo ad angoli retti."""
    t.rettangolo(cx - w / 2, cy - h / 2, w, h)
    t.testo(cx, cy, testo, fs)


ROMBO = (0.17, 0.14)   # semi-larghezza e semi-altezza dei nodi di decisione e di merge


def rombo(t: Tela, cx, cy):
    hw, hh = ROMBO
    t.poligono([(cx, cy - hh), (cx + hw, cy), (cx, cy + hh), (cx - hw, cy)])


def inizio(t: Tela, cx, cy, r=0.09):
    t.cerchio(cx, cy, r, fc=INK)


def fine(t: Tela, cx, cy, r=0.11):
    t.cerchio(cx, cy, r, fc="white")
    t.cerchio(cx, cy, r * 0.55, fc=INK, z=4)


# ---------------------------------------------------------------------------------------------
# Package diagram
# ---------------------------------------------------------------------------------------------
FS_PACKAGE = 8.5
_LINGUETTA = 0.08


def misura_package(titolo: str, righe: list[str], fs: float = FS_PACKAGE):
    w = max([larghezza(titolo, fs, "bold")] + [larghezza(r, fs) for r in righe]) + 0.28
    return w, (len(righe) + 1) * riga(fs) + 0.2 + _LINGUETTA


def package(t: Tela, cx, cy, w, h, titolo: str, righe: list[str], fs: float = FS_PACKAGE):
    """Package: rettangolo grigio chiaro con la linguetta in alto a sinistra, nome in grassetto
    e una riga per elemento contenuto."""
    x0, y0 = cx - w / 2, cy - h / 2 + _LINGUETTA
    t.rettangolo(x0, y0 - _LINGUETTA, min(0.32, w / 3), _LINGUETTA, fc=FILL)
    t.rettangolo(x0, y0, w, h - _LINGUETTA, fc=FILL)
    for i, r in enumerate([titolo] + righe):
        t.testo(x0 + 0.14, y0 + 0.1 + riga(fs) * (i + 0.5), r, fs, ha="left", weight="bold" if i == 0 else "normal")


def misura_modulo(righe: list[tuple[str, str]], fs: float = FS_PACKAGE):
    """righe: (testo, "bold" | "normal")."""
    return max(larghezza(r, fs, p) for r, p in righe) + 0.4, len(righe) * riga(fs) + 0.24


def modulo(t: Tela, cx, cy, w, h, righe: list[tuple[str, str]], fs: float = FS_PACKAGE):
    """Modulo alla radice di src/: rettangolo bianco con testo centrato («module», nome, ...)."""
    t.rettangolo(cx - w / 2, cy - h / 2, w, h)
    y = cy - (len(righe) - 1) * riga(fs) / 2
    for r, peso in righe:
        t.testo(cx, y, r, fs if peso == "bold" else fs - 1, weight=peso)
        y += riga(fs)


def misura_artefatto(righe: list[str], fs: float = FS_PACKAGE):
    return max([larghezza(r, fs) for r in righe] + [larghezza("«artifact»", fs - 1)]) + 0.34, \
        (len(righe) + 1) * riga(fs) + 0.18


def artefatto(t: Tela, cx, cy, w, h, righe: list[str], fs: float = FS_PACKAGE):
    """Artefatto (file): nota con l'angolo in alto a destra piegato, «artifact» sopra il nome."""
    x0, y0, c = cx - w / 2, cy - h / 2, 0.1
    t.poligono([(x0, y0), (x0 + w - c, y0), (x0 + w, y0 + c), (x0 + w, y0 + h), (x0, y0 + h)])
    t.linea([(x0 + w - c, y0), (x0 + w - c, y0 + c), (x0 + w, y0 + c)], z=4)
    y = y0 + 0.09 + riga(fs) / 2
    t.testo(cx, y, "«artifact»", fs - 1)
    for r in righe:
        y += riga(fs)
        t.testo(cx, y, r, fs)


# ---------------------------------------------------------------------------------------------
# Class diagram
# ---------------------------------------------------------------------------------------------
FS_CLASSE = 8.0


def _scomparti(attributi, operazioni, stereotipo, fs):
    h_nome = riga(fs + 0.5) + 0.16 + (riga(fs - 0.5) if stereotipo else 0)
    h_attr = max(1, len(attributi)) * riga(fs) + 0.12
    h_op = max(1, len(operazioni)) * riga(fs) + 0.12
    return h_nome, h_attr, h_op


def misura_classe(nome, attributi, operazioni, stereotipo=None, fs: float = FS_CLASSE):
    """operazioni: lista di (testo, attiva)."""
    w = max([larghezza(nome, fs + 0.5, "bold"), larghezza(stereotipo or "", fs - 0.5)]
            + [larghezza(a, fs) for a in attributi] + [larghezza(o, fs) for o, _ in operazioni]) + 0.26
    return w, sum(_scomparti(attributi, operazioni, stereotipo, fs))


def classe(t: Tela, cx, cy, w, h, nome, attributi, operazioni, stereotipo=None, sottolinea=False,
           fs: float = FS_CLASSE):
    """Classe a tre scomparti (nome, attributi, operazioni). Le operazioni non attive sono in grigio;
    sottolinea=True sottolinea le operazioni (membri statici, es. funzioni di modulo)."""
    h_nome, h_attr, _ = _scomparti(attributi, operazioni, stereotipo, fs)
    x0, y0 = cx - w / 2, cy - h / 2
    t.rettangolo(x0, y0, w, h)
    for yy in (y0 + h_nome, y0 + h_nome + h_attr):
        t.linea([(x0, yy), (x0 + w, yy)], z=4)
    if stereotipo:
        t.testo(cx, y0 + 0.08 + riga(fs - 0.5) / 2, stereotipo, fs - 0.5)
        t.testo(cx, y0 + 0.08 + riga(fs - 0.5) + riga(fs + 0.5) / 2, nome, fs + 0.5, weight="bold")
    else:
        t.testo(cx, y0 + h_nome / 2, nome, fs + 0.5, weight="bold")
    for i, a in enumerate(attributi):
        t.testo(x0 + 0.13, y0 + h_nome + 0.06 + riga(fs) * (i + 0.5), a, fs, ha="left")
    for i, (o, attiva) in enumerate(operazioni):
        yy = y0 + h_nome + h_attr + 0.06 + riga(fs) * (i + 0.5)
        colore = INK if attiva else CHIARO
        t.testo(x0 + 0.13, yy, o, fs, ha="left", color=colore)
        if sottolinea and o.strip()[:1] in "+-":
            t.linea([(x0 + 0.13, yy + 0.075), (x0 + 0.13 + larghezza(o, fs), yy + 0.075)], lw=0.6, color=colore, z=5)


# ---------------------------------------------------------------------------------------------
# Call graph
# ---------------------------------------------------------------------------------------------
FS_NODO = 8.0
H_NODO = 0.27


def misura_nodo(testo: str, stile: str = "normale", fs: float = FS_NODO):
    return larghezza(testo, fs, "bold" if stile == "entry" else "normal") + 0.22, H_NODO


def nodo(t: Tela, cx, cy, w, h, testo, stile: str = "normale", fs: float = FS_NODO):
    """Unita' del call graph: riquadro arrotondato. stile: "normale", "entry" (bordo spesso),
    "morta" (tratteggiato, testo grigio: non raggiungibile), "grigio" (fondo grigio: raggiungibile
    ma mostrata solo perche' chiamata da unita' mostrate per altri motivi)."""
    t.rettangolo(cx - w / 2, cy - h / 2, w, h, raggio=0.06, fc=FILL if stile == "grigio" else "white",
                 ec=GREY if stile == "morta" else INK, lw=LW * (1.8 if stile == "entry" else 1),
                 ls=(0, (4, 2)) if stile == "morta" else "-")
    t.testo(cx, cy, testo, fs, color="#4B5563" if stile == "morta" else INK,
            weight="bold" if stile == "entry" else "normal")


def gruppo(t: Tela, x0, y0, x1, y1, testo, fs: float = 8.0):
    """Riquadro tratteggiato grigio che raggruppa elementi (unita' dello stesso file o classe)."""
    t.rettangolo(x0, y0, x1 - x0, y1 - y0, fc="none", ec=CHIARO, lw=0.9, ls=(0, (5, 3)), z=1)
    t.testo(x0 + 0.1, y0 + 0.16, testo, fs, ha="left", color="#374151")


# ---------------------------------------------------------------------------------------------
# Data flow diagram (notazione Gane-Sarson)
# ---------------------------------------------------------------------------------------------
FS_DFD = 8.5
_BANDA = 0.24


def misura_processo(titolo: str, rif: list[str], fs: float = FS_DFD):
    w = max([larghezza(titolo, fs, "bold")] + [larghezza(r, fs - 1.5) for r in rif]) + 0.4
    return max(w, 1.3), _BANDA + 0.16 + riga(fs) + len(rif) * riga(fs - 1.5) + 0.12


def processo(t: Tela, cx, cy, w, h, numero, titolo: str, rif: list[str], fs: float = FS_DFD):
    """Processo: riquadro arrotondato con una banda in alto per il numero; sotto il nome in
    grassetto e i riferimenti al codice in piccolo."""
    x0, y0 = cx - w / 2, cy - h / 2
    t.rettangolo(x0, y0, w, h, raggio=0.09)
    t.linea([(x0, y0 + _BANDA), (x0 + w, y0 + _BANDA)], lw=0.8, z=4)
    t.testo(cx, y0 + _BANDA / 2, str(numero), fs - 1)
    y = y0 + _BANDA + 0.1 + riga(fs) / 2
    t.testo(cx, y, titolo, fs, weight="bold")
    y += riga(fs) / 2 + 0.04
    for r in rif:
        t.testo(cx, y + riga(fs - 1.5) / 2, r, fs - 1.5, color="#374151")
        y += riga(fs - 1.5)


_CELLA = 0.36


def misura_archivio(sid: str, nome: str, fs: float = FS_DFD):
    return _CELLA + larghezza(nome, fs) + 0.3, riga(fs) + 0.2


def archivio(t: Tela, cx, cy, w, h, sid, nome, fs: float = FS_DFD):
    """Archivio dati: rettangolo grigio aperto a destra, con la cella dell'identificativo (D1, D2...)."""
    x0, y0 = cx - w / 2, cy - h / 2
    t.rettangolo(x0, y0, w, h, fc=FILL, ec="none")
    t.linea([(x0 + w, y0), (x0, y0), (x0, y0 + h), (x0 + w, y0 + h)], z=4)
    t.linea([(x0 + _CELLA, y0), (x0 + _CELLA, y0 + h)], z=4)
    t.testo(x0 + _CELLA / 2, cy, sid, fs, weight="bold")
    t.testo(x0 + _CELLA + 0.12, cy, nome, fs, ha="left")


def misura_entita(nome: str, fs: float = FS_DFD):
    return larghezza(nome, fs, "bold") + 0.6, riga(fs) + 0.34


def entita(t: Tela, cx, cy, w, h, nome, fs: float = FS_DFD):
    """Entita' esterna (chi fornisce o riceve dati): rettangolo con bordo spesso."""
    t.rettangolo(cx - w / 2, cy - h / 2, w, h, lw=LW * 1.8)
    t.testo(cx, cy, nome, fs, weight="bold")
