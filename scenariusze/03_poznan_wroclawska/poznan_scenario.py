# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "sionna==0.19.2",
#     "matplotlib",
#     "mapbox-earcut",
# ]
# ///
"""
SCENARIUSZ 03 – Poznań, aNB celujący wzdłuż ul. Wrocławskiej
============================================================

CO ROBI
  Buduje scenę 3D z budynków OpenStreetMap (dane/osm/map.osm), stawia aNB i liczy mapę zasięgu
  bez RIS: moc odbieraną P_rx [dBm] i RSSI [dBm] (sygnał + szum odbiornika) na wysokości UE_H.
  aNB: dach Kupca Poznańskiego, przesunięty na przedłużenie osi ul. Wrocławskiej –
  antena celuje wzdłuż ulicy na północ, w stronę Starego Rynku.

  Budynki: obrysy z OSM -> bryły 3D; wysokość z tagu `height` albo `building:levels` x FLOOR_H,
  bez danych -> DEFAULT_BUILDING_H. Dziedzińce (multipolygony z otworami) zostają otwarte.
  Układ współrzędnych: metry od środka mapy, x -> wschód, y -> północ.

JAK URUCHOMIĆ
tutaj gowno prawda akurat ->   dwuklik na uruchom.bat   (albo w terminalu w tym folderze:  py -m uv run poznan_scenario.py)

CO ZMIENIAĆ (sekcja PARAMETRY)
  TX_POWER_DBM, BANDWIDTH_HZ, NOISE_FIGURE_DB   moc aNB, pasmo i szumy (RSSI)
  ANB_LATLON, ANB_HEIGHT / ANB_MAST             gdzie stoi aNB i na jakiej wysokości
  ANB_LOOK_AT_LATLON                            w który punkt celuje antena
  HEIGHT_OVERRIDE                               ręczne wysokości budynków (id drogi OSM -> metry)

WYNIKI  ->  results/<data>_bez_ris_<moc>dBm/
  mapa_mocy_bez_ris.png    moc odbierana P_rx [dBm] (szare = brak sygnału)
  mapa_rssi_bez_ris.png    RSSI [dBm] na ulicach (najciemniejszy kolor = sam szum)
  wysokosci_budynkow.png   wysokości budynków użytych w symulacji
  render_*.png             render 3D sceny
  mapa_bez_ris.npz         surowe dane mapy (path gain, środki komórek, RSSI) do dalszej analizy

Ten plik jest też modułem, z którego mogą korzystać inne skrypty (import poznan_scenario as S).
"""

import os
import struct
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

if os.name == "nt" and "DRJIT_LIBLLVM_PATH" not in os.environ:
    for _p in (r"C:\Program Files\LLVM\bin\LLVM-C.dll",
               r"C:\Program Files (x86)\LLVM\bin\LLVM-C.dll"):
        if os.path.exists(_p):
            os.environ["DRJIT_LIBLLVM_PATH"] = _p
            break
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.patches import Polygon as MplPolygon
import mapbox_earcut as earcut

from sionna.rt import load_scene, PlanarArray, Transmitter, Camera

# =============================================================================
# PARAMETRY
# =============================================================================
FREQ_HZ = 7.75e9                       # częstotliwość nośna [Hz]
TX_POWER_DBM = 50.0                    # moc na wyjściu anteny aNB [dBm]
BANDWIDTH_HZ = 100e6                   # pasmo kanału (RSSI = sygnał + szum w tym paśmie)
NOISE_FIGURE_DB = 7.0                  # współczynnik szumów odbiornika UE [dB]
# moc szumu odbiornika: -174 dBm/Hz + 10log10(pasmo) + NF  (dla 100 MHz i NF 7 dB = -87 dBm)
NOISE_DBM = -174.0 + 10 * __import__("math").log10(BANDWIDTH_HZ) + NOISE_FIGURE_DB

# mapa OSM wspólna dla wszystkich scenariuszy: <repo>/dane/osm/map.osm
OSM_FILE = Path(__file__).resolve().parents[2] / "dane" / "osm" / "map.osm"
FLOOR_H = 3.5                          # wysokość kondygnacji [m]
DEFAULT_BUILDING_H = 12.0              # gdy OSM nie podaje wysokości ani liczby pięter
SKIP_BUILDING_TYPES = {"roof"}         # wiaty/zadaszenia – nie stawiamy ich jako brył do ziemi
HEIGHT_OVERRIDE = {}                   # ręczne poprawki: {"id drogi OSM": wysokość_m}

# aNB – współrzędne geograficzne: dach Kupca Poznańskiego, na przedłużeniu osi ul. Wrocławskiej,
# 2 m za północno-wschodnią krawędzią dachu (ok. 35 m od wylotu ulicy)
ANB_LATLON = (52.4053299, 16.9326797)
ANB_HEIGHT = None                      # None = dach budynku pod aNB + ANB_MAST; albo liczba [m]
ANB_MAST = 3.0                         # maszt nad dachem [m]
ANB_LOOK_AT_LATLON = (52.4072207, 16.9332490)  # wzdłuż osi Wrocławskiej (węzeł OSM przy zakręcie do Rynku)
TX_ROWS, TX_COLS = 8, 8                # antena 8x8, wzorzec 3GPP TR 38.901

UE_H = 1.5                             # wysokość UE / płaszczyzny mapy [m]

# Solver (mapa pokrycia)
MAX_DEPTH = 5                          # maks. liczba odbić promienia
DIFFRACTION = True                     # dyfrakcja na krawędziach budynków (ugięcie fali za narożnik)
SAMPLES_PER_TX = 5 * 10**6             # liczba promieni z aNB – więcej = gładsza mapa, dłużej
CELL_SIZE = (1.0, 1.0)                 # rozmiar komórki mapy [m]

RENDER_3D = True                       # render 3D sceny (kilka sekund na widok)
RENDER_RES = (1280, 1000)              # rozdzielczość renderów [px]
RENDER_SAMPLES = 64                    # próbki na piksel (jakość renderu)

# --- ścieżki (nie trzeba zmieniać) ---
HERE = Path(__file__).resolve().parent            # folder tego scenariusza
SCENE_DIR = HERE / "scene"                        # geometria generowana przy każdym uruchomieniu
RESULTS_DIR = HERE / "results"                    # wyniki: nowy podfolder na każde uruchomienie

_M_PER_DEG_LAT = 111_320.0                        # metrów na stopień szerokości geograficznej


# =============================================================================
# 1) OSM -> geometria
# =============================================================================
class OsmMap:
    """Wczytany plik .osm: węzły (lat/lon), drogi (listy węzłów + tagi), relacje.
    Przelicza współrzędne geograficzne na metry względem środka mapy (x = wschód, y = północ)."""

    def __init__(self, path):
        root = ET.parse(path).getroot()
        b = root.find("bounds")
        self.bounds = tuple(float(b.get(k)) for k in ("minlat", "minlon", "maxlat", "maxlon"))
        self.lat0 = (self.bounds[0] + self.bounds[2]) / 2
        self.lon0 = (self.bounds[1] + self.bounds[3]) / 2
        self.nodes = {n.get("id"): (float(n.get("lat")), float(n.get("lon"))) for n in root.iter("node")}
        self.ways = {}
        for w in root.iter("way"):
            self.ways[w.get("id")] = ([nd.get("ref") for nd in w.iter("nd")],
                                      {t.get("k"): t.get("v") for t in w.iter("tag")})
        self.relations = []
        for r in root.iter("relation"):
            self.relations.append(([(m.get("type"), m.get("ref"), m.get("role")) for m in r.iter("member")],
                                   {t.get("k"): t.get("v") for t in r.iter("tag")}))

    def xy(self, lat, lon):
        """(lat, lon) -> (x, y) w metrach od środka mapy (rzut lokalny, dokładny na kilkaset metrów)."""
        return np.array([(lon - self.lon0) * _M_PER_DEG_LAT * np.cos(np.radians(self.lat0)),
                         (lat - self.lat0) * _M_PER_DEG_LAT])

    def way_xy(self, refs):
        """Lista id węzłów drogi -> tablica punktów [N, 2] w metrach."""
        pts = [self.nodes[r] for r in refs if r in self.nodes]
        return np.array([self.xy(*p) for p in pts]) if pts else np.zeros((0, 2))

    def extent(self):
        """Zakres mapy w metrach: (xmin, xmax, ymin, ymax)."""
        lo, hi = self.xy(self.bounds[0], self.bounds[1]), self.xy(self.bounds[2], self.bounds[3])
        return lo[0], hi[0], lo[1], hi[1]


def _height(tags, way_id=None):
    """Wysokość budynku [m] i jej źródło: HEIGHT_OVERRIDE > tag height > building:levels x FLOOR_H
    > DEFAULT_BUILDING_H."""
    if way_id in HEIGHT_OVERRIDE:
        return float(HEIGHT_OVERRIDE[way_id]), "ręcznie"
    h = tags.get("height")
    if h:
        try:
            return float(h.replace("m", "").strip()), "height"
        except ValueError:
            pass
    lv = tags.get("building:levels")
    if lv:
        try:
            return float(lv.split(";")[0]) * FLOOR_H, "piętra"
        except ValueError:
            pass
    return DEFAULT_BUILDING_H, "domyślna"


def _signed_area(p):
    """Pole wielokąta ze znakiem (> 0 = wierzchołki przeciwnie do ruchu wskazówek zegara)."""
    x, y = p[:, 0], p[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def _clean_ring(p):
    """Usuwa zdublowany punkt zamykający i punkty leżące jeden na drugim."""
    if len(p) > 1 and np.allclose(p[0], p[-1]):
        p = p[:-1]
    keep = [0] + [i for i in range(1, len(p)) if np.linalg.norm(p[i] - p[i - 1]) > 1e-3]
    return p[keep]


def _assemble_rings(osm, way_ids):
    """Skleja fragmenty dróg (outer/inner multipolygonu) w zamknięte pierścienie."""
    segs = [list(osm.ways[w][0]) for w in way_ids if w in osm.ways]
    rings = []
    while segs:
        ring = segs.pop(0)
        changed = True
        while ring[0] != ring[-1] and changed:
            changed = False
            for i, s in enumerate(segs):
                if s[0] == ring[-1]:
                    ring += s[1:]
                elif s[-1] == ring[-1]:
                    ring += s[::-1][1:]
                elif s[-1] == ring[0]:
                    ring = s[:-1] + ring
                elif s[0] == ring[0]:
                    ring = s[::-1][:-1] + ring
                else:
                    continue
                segs.pop(i)
                changed = True
                break
        if ring[0] == ring[-1] and len(ring) >= 4:
            rings.append(osm.way_xy(ring))
    return rings


def load_buildings(osm):
    """Lista budynków: dict(outer=[N,2], holes=[[M,2],...], h=wysokość, src=źródło wysokości, tags)."""
    out, in_rel = [], set()
    for members, tags in osm.relations:
        if tags.get("type") != "multipolygon" or "building" not in tags:
            continue
        if tags["building"] in SKIP_BUILDING_TYPES:
            continue
        outers = _assemble_rings(osm, [r for t, r, role in members if t == "way" and role == "outer"])
        inners = _assemble_rings(osm, [r for t, r, role in members if t == "way" and role == "inner"])
        in_rel.update(r for t, r, _ in members if t == "way")
        h, src = _height(tags)
        for o in outers:
            out.append(dict(outer=o, holes=inners, h=h, src=src, tags=tags))
    for wid, (refs, tags) in osm.ways.items():
        if "building" not in tags or wid in in_rel or tags["building"] in SKIP_BUILDING_TYPES:
            continue
        if len(refs) < 4 or refs[0] != refs[-1]:
            continue
        h, src = _height(tags, wid)
        out.append(dict(outer=osm.way_xy(refs), holes=[], h=h, src=src, tags=tags))
    for b in out:
        b["outer"] = _clean_ring(b["outer"])
        b["holes"] = [_clean_ring(hh) for hh in b["holes"] if _point_in_poly(hh.mean(0), b["outer"])]
    return [b for b in out if len(b["outer"]) >= 3]


def _point_in_poly(pt, poly):
    """Czy punkt leży w wielokącie (test promienia)."""
    x, y = pt
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, axis=0)):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def building_at(buildings, pt):
    """Budynek, w którym leży punkt (x, y), albo None (ulica / dziedziniec)."""
    for b in buildings:
        if _point_in_poly(pt, b["outer"]) and not any(_point_in_poly(pt, h) for h in b["holes"]):
            return b
    return None


def inside_buildings(buildings, pts):
    """Maska punktów [..., 2] leżących wewnątrz budynków (dziedzińce = na zewnątrz)."""
    from matplotlib.path import Path as MplPath
    flat = pts.reshape(-1, 2)
    mask = np.zeros(len(flat), bool)
    for b in buildings:
        m = MplPath(b["outer"]).contains_points(flat)
        for h in b["holes"]:
            m &= ~MplPath(h).contains_points(flat)
        mask |= m
    return mask.reshape(pts.shape[:-1])


def extrude(b):
    """Bryła budynku: dach (z otworami na dziedzińce) + ściany. Zwraca (wierzchołki, trójkąty)."""
    outer = b["outer"] if _signed_area(b["outer"]) > 0 else b["outer"][::-1]          # CCW
    holes = [h if _signed_area(h) < 0 else h[::-1] for h in b["holes"]]                  # CW
    rings = [outer] + holes
    flat = np.vstack(rings).astype(np.float64)
    ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
    tri = np.asarray(earcut.triangulate_float64(flat, ends)).reshape(-1, 3)
    h = b["h"]
    verts = [np.column_stack([flat, np.full(len(flat), h)])]
    faces = []
    for t in tri:                                                # dach, normalna +z
        a, c, d = flat[t]
        faces.append(t if (c[0] - a[0]) * (d[1] - a[1]) - (c[1] - a[1]) * (d[0] - a[0]) > 0 else t[::-1])
    for ring in rings:                                           # ściany, normalne na zewnątrz
        k = len(ring)
        base = sum(len(v) for v in verts)
        v = np.vstack([np.column_stack([ring, np.zeros(k)]), np.column_stack([ring, np.full(k, h)])])
        verts.append(v)
        for i in range(k):
            j = (i + 1) % k
            faces.append([base + i, base + j, base + k + j])
            faces.append([base + i, base + k + j, base + k + i])
    return np.vstack(verts), np.array(faces, dtype=np.int64)


def _write_ply(path, v, f):
    """Zapisuje siatkę trójkątów do binarnego pliku PLY (format czytany przez Mitsubę/Sionnę)."""
    with open(path, "wb") as fh:
        fh.write((
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(v)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            f"element face {len(f)}\n"
            "property list uchar int vertex_indices\nend_header\n"
        ).encode("ascii"))
        fh.write(np.asarray(v, dtype="<f4").tobytes())
        for tri in f:
            fh.write(struct.pack("<B3i", 3, *map(int, tri)))


def build_scene_files(osm, buildings):
    """Generuje scenę dla Sionny w ./scene/: wszystkie budynki w jednym PLY (beton ITU),
    grunt (suchy grunt ITU) i scene.xml. Zwraca ścieżkę do scene.xml."""
    (SCENE_DIR / "meshes").mkdir(parents=True, exist_ok=True)
    vs, fs, n = [], [], 0
    for b in buildings:
        v, f = extrude(b)
        vs.append(v); fs.append(f + n); n += len(v)
    _write_ply(SCENE_DIR / "meshes" / "buildings.ply", np.vstack(vs), np.vstack(fs))
    x0, x1, y0, y1 = osm.extent()
    m = 30.0
    g = np.array([[x0 - m, y0 - m, 0], [x1 + m, y0 - m, 0], [x1 + m, y1 + m, 0], [x0 - m, y1 + m, 0]])
    _write_ply(SCENE_DIR / "meshes" / "ground.ply", g, np.array([[0, 1, 2], [0, 2, 3]]))
    xml = ['<scene version="2.1.0">',
           '  <emitter type="constant"><rgb name="radiance" value="1.0 1.0 1.0"/></emitter>',
           '  <bsdf type="diffuse" id="mat-itu_concrete"><rgb name="reflectance" value="0.6 0.6 0.6"/></bsdf>',
           '  <bsdf type="diffuse" id="mat-itu_medium_dry_ground">'
           '<rgb name="reflectance" value="0.35 0.30 0.22"/></bsdf>']
    for name, mat in [("buildings", "mat-itu_concrete"), ("ground", "mat-itu_medium_dry_ground")]:
        xml += [f'  <shape type="ply" id="{name}">',
                f'    <string name="filename" value="meshes/{name}.ply"/>',
                '    <boolean name="face_normals" value="true"/>',
                f'    <ref id="{mat}" name="bsdf"/>',
                '  </shape>']
    xml.append("</scene>")
    p = SCENE_DIR / "scene.xml"
    p.write_text("\n".join(xml))
    return p


# =============================================================================
# 2) Wykresy
# =============================================================================
def draw_map(ax, osm, buildings, anb_xy=None, label_streets=True):
    """Rysuje na osiach obrysy budynków (szare), nazwy ulic z OSM i pozycję aNB (czerwony trójkąt)."""
    for b in buildings:
        ax.add_patch(MplPolygon(b["outer"], closed=True, fc="0.3", ec="k", lw=0.4, zorder=3))
        for h in b["holes"]:
            ax.add_patch(MplPolygon(h, closed=True, fc="none", ec="k", lw=0.4, zorder=3))
    if label_streets:
        done = set()
        for refs, tags in osm.ways.values():
            name = tags.get("name")
            if "highway" not in tags or not name or tags["highway"] == "platform" or name in done:
                continue
            p = osm.way_xy(refs)
            if len(p) < 2:
                continue
            seg = np.argmax(np.linalg.norm(np.diff(p, axis=0), axis=1))
            mid = (p[seg] + p[seg + 1]) / 2
            ang = np.degrees(np.arctan2(*(p[seg + 1] - p[seg])[::-1]))
            ang = ang - 180 if ang > 90 else ang + 180 if ang < -90 else ang
            ax.text(*mid, name, fontsize=6.5, rotation=ang, ha="center", va="center", zorder=6,
                    clip_on=True, bbox=dict(boxstyle="round,pad=0.15", fc="w", ec="none", alpha=0.7))
            done.add(name)
    if anb_xy is not None:
        ax.plot(*anb_xy, "^", c="red", ms=12, mec="k", zorder=7, label="aNB")


def rm_power_dbm(rm):
    """Moc sygnału P_rx [dBm] na komórkach mapy (-inf = brak ścieżki) + środki komórek."""
    pg = np.asarray(rm.path_gain.numpy())[0]
    with np.errstate(divide="ignore"):
        return 10 * np.log10(pg) + TX_POWER_DBM, np.asarray(rm.cell_centers.numpy())


def rssi_dbm(p_dbm):
    """RSSI = moc sygnału + szum w paśmie BANDWIDTH_HZ (jedna komórka – bez interferencji)."""
    return 10 * np.log10(10 ** (p_dbm / 10) + 10 ** (NOISE_DBM / 10))


def plot_power_map(p, cc, osm, buildings, anb_xy, filename, title, label, lo=None):
    """Mapa mocy [dBm] na tle budynków. Skala w pasmach co 5 dB dopasowana do danych
    (lo = dolna granica, np. poziom szumu); NaN = szare."""
    dx, dy = CELL_SIZE
    ext = [cc[..., 0].min() - dx / 2, cc[..., 0].max() + dx / 2,
           cc[..., 1].min() - dy / 2, cc[..., 1].max() + dy / 2]
    fin = p[np.isfinite(p)]
    STEP = 5.0
    if lo is None:
        lo = np.floor(np.percentile(fin, 2) / STEP) * STEP
    hi = np.ceil(np.percentile(fin, 99.5) / STEP) * STEP
    levels = np.arange(lo, hi + STEP, STEP)
    cmap = plt.get_cmap("turbo", len(levels) - 1).copy()
    cmap.set_bad("0.85"); cmap.set_under("#1b0c41"); cmap.set_over("#ffffff")
    fig, ax = plt.subplots(figsize=(11, 12), constrained_layout=True)
    im = ax.imshow(np.where(np.isfinite(p), p, np.nan), origin="lower", extent=ext, cmap=cmap,
                   norm=BoundaryNorm(levels, cmap.N), interpolation="nearest")
    draw_map(ax, osm, buildings, anb_xy)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal"); ax.set_xlabel("x [m] (wschód)"); ax.set_ylabel("y [m] (północ)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", ticks=levels, extend="both",
                      fraction=0.04, pad=0.03)
    cb.set_label(label)
    ax.grid(alpha=0.25, ls=":")
    fig.savefig(filename, dpi=140)
    plt.close(fig)
    print(f"Zapisano {filename}")


def plot_heights(osm, buildings, anb_xy, filename):
    """Mapa wysokości budynków użytych w symulacji (kreskowane = brak danych w OSM)."""
    fig, ax = plt.subplots(figsize=(11, 12), constrained_layout=True)
    cmap = plt.get_cmap("viridis")
    hs = [b["h"] for b in buildings]
    norm = plt.Normalize(min(hs), max(hs))
    for b in buildings:
        ax.add_patch(MplPolygon(b["outer"], closed=True, fc=cmap(norm(b["h"])), ec="k", lw=0.4,
                                hatch="//" if b["src"] == "domyślna" else None))
        c = b["outer"].mean(0)
        ax.text(*c, f"{b['h']:.0f}", fontsize=6, ha="center", va="center", color="w", clip_on=True)
    draw_map(ax, osm, [], anb_xy)
    x0, x1, y0, y1 = osm.extent()
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
    ax.set_title("Wysokości budynków z OSM [m] (kreskowane = brak danych, przyjęto "
                 f"{DEFAULT_BUILDING_H:.0f} m)")
    fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, label="wysokość [m]", fraction=0.04)
    fig.savefig(filename, dpi=140)
    plt.close(fig)
    print(f"Zapisano {filename}")


# =============================================================================
# Main
# =============================================================================
def main():
    """Cały przebieg: OSM -> scena 3D -> aNB -> mapa pokrycia (moc, RSSI) -> render 3D."""
    out_dir = RESULTS_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S}_bez_ris_{TX_POWER_DBM:.0f}dBm"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Wyniki -> {out_dir}")

    print("1) Wczytuję OSM i buduję scenę…")
    osm = OsmMap(HERE / OSM_FILE)
    buildings = load_buildings(osm)
    srcs = {s: sum(b["src"] == s for b in buildings) for s in ("height", "piętra", "domyślna", "ręcznie")}
    print(f"   budynków: {len(buildings)}  (źródło wysokości: {srcs})")
    scene = load_scene(str(build_scene_files(osm, buildings)))
    scene.frequency = FREQ_HZ

    anb_xy = osm.xy(*ANB_LATLON)
    under = building_at(buildings, anb_xy)
    if ANB_HEIGHT is not None:
        anb_z = ANB_HEIGHT
    else:
        anb_z = (under["h"] if under else 0.0) + ANB_MAST
    look = osm.xy(*ANB_LOOK_AT_LATLON)
    if under:
        bname = f"{under['tags'].get('name', 'bez nazwy')} ({under['h']:.1f} m, {under['src']})"
    else:
        bname = "brak (aNB na ulicy)"
    print(f"   aNB: x={anb_xy[0]:.1f} m, y={anb_xy[1]:.1f} m, h={anb_z:.1f} m, budynek: {bname}")
    plot_heights(osm, buildings, anb_xy, out_dir / "wysokosci_budynkow.png")

    scene.tx_array = PlanarArray(TX_ROWS, TX_COLS, 0.5, 0.5, "tr38901", "V")
    scene.rx_array = PlanarArray(1, 1, 0.5, 0.5, "iso", "V")
    scene.add(Transmitter("aNB", position=[float(anb_xy[0]), float(anb_xy[1]), float(anb_z)],
                          look_at=[float(look[0]), float(look[1]), UE_H], power_dbm=TX_POWER_DBM))
    print(f"   P_tx = {TX_POWER_DBM:.1f} dBm, f = {FREQ_HZ/1e9:.2f} GHz")

    print("2) Mapa pokrycia BEZ RIS…")
    x0, x1, y0, y1 = osm.extent()
    rm = scene.coverage_map(max_depth=MAX_DEPTH, num_samples=SAMPLES_PER_TX, cm_cell_size=CELL_SIZE,
                            cm_center=[(x0 + x1) / 2, (y0 + y1) / 2, UE_H],
                            cm_size=[x1 - x0, y1 - y0], cm_orientation=[0.0, 0.0, 0.0],
                            los=True, reflection=True, diffraction=DIFFRACTION, scattering=False, ris=False)
    p, cc = rm_power_dbm(rm)
    plot_power_map(p, cc, osm, buildings, anb_xy, out_dir / "mapa_mocy_bez_ris.png",
                   f"Moc odbierana BEZ RIS – P_tx = {TX_POWER_DBM:.0f} dBm @ {FREQ_HZ/1e9:.2f} GHz",
                   "P_rx [dBm]  (szare = brak sygnału)")

    # RSSI: na ulicach (komórki poza budynkami) – sygnał + szum
    inside = inside_buildings(buildings, cc[..., :2])
    rssi = np.where(inside, np.nan, rssi_dbm(p))
    rssi_lo = np.floor(NOISE_DBM / 5) * 5
    plot_power_map(rssi, cc, osm, buildings, anb_xy, out_dir / "mapa_rssi_bez_ris.png",
                   f"RSSI BEZ RIS – P_tx = {TX_POWER_DBM:.0f} dBm, pasmo {BANDWIDTH_HZ/1e6:.0f} MHz, "
                   f"NF {NOISE_FIGURE_DB:.0f} dB",
                   f"RSSI [dBm]  (szum odbiornika = {NOISE_DBM:.1f} dBm – najciemniejszy kolor)",
                   lo=rssi_lo)
    v = rssi[np.isfinite(rssi)]
    print(f"   szum w paśmie {BANDWIDTH_HZ/1e6:.0f} MHz: {NOISE_DBM:.1f} dBm")
    print(f"   RSSI na ulicach: mediana {np.median(v):.1f} dBm, "
          f"10% najgorszych < {np.percentile(v, 10):.1f} dBm, "
          f"punkty z samym szumem (brak sygnału): {100 * np.mean(~np.isfinite(p[~inside])):.1f} %")
    np.savez_compressed(out_dir / "mapa_bez_ris.npz", path_gain=np.asarray(rm.path_gain.numpy())[0],
                        cell_centers=cc, rssi_dbm=rssi)

    if RENDER_3D:
        print("3) Render 3D…")
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        views = {"top": ([cx, cy, 450.0], [cx, cy + 0.1, 0.0]),
                 "z_poludnia": ([anb_xy[0] - 40, anb_xy[1] - 160, 120.0], [cx, cy + 20, 0.0])}
        for vname, (pos, la) in views.items():
            scene.add(Camera(f"cam_{vname}", position=pos, look_at=la))
            fn = out_dir / f"render_{vname}.png"
            scene.render_to_file(camera=f"cam_{vname}", filename=str(fn),
                                 num_samples=RENDER_SAMPLES, resolution=RENDER_RES)
            print(f"Zapisano {fn}")


if __name__ == "__main__":
    main()
