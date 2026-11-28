# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "sionna==0.19.2",   # ostatnia wersja z klasą RIS (sionna-rt 1.x/2.x jej nie ma)
#     "matplotlib",
# ]
# ///
"""
SCENARIUSZ 01 – sztuczna ulica testowa z RIS (Sionna RT 0.19.2, 7.75 GHz)
==========================================================================

CO ROBI
  Porównuje zasięg aNB w bocznej ulicy (strefie cienia) BEZ i Z RIS. RIS może być:
  idealnym reflektorem z Sionny, Twoim projektem kątowym, mapą faz z CSV albo
  1-bitowym RIS 16x8 z codebooka (dane/codebook/ris_codebook.csv) – domyślnie.

JAK URUCHOMIĆ
  dwuklik na uruchom.bat   (albo w terminalu w tym folderze:  py -m uv run ris_scenario.py)
  Pierwsze uruchomienie sam pobiera Pythona 3.11 + Sionnę (kilka minut). Obliczenia ~5 min na CPU.

CO ZMIENIAĆ
  Wszystko w sekcji "PARAMETRY" poniżej – najważniejsze:
    TX_POWER_DBM   moc aNB          RIS_PROFILE  skąd fazy RIS      RIS_CODE    słowo kodowe / "auto"
    RIS_NORMAL     orientacja RIS   RIS_POS      położenie RIS      RENDER_3D   render 3D tak/nie

WYNIKI  ->  results/<data>_<profil>_<moc>dBm/
  radio_maps.png         mapa mocy całej sceny bez / z RIS + zysk (mapa pokrycia, ray shooting)
  shadow_zone_paths.png  moc w strefie cienia liczona dokładnie (PathSolver) – tu widać mały RIS
  ris_pattern.png        profil fazy RIS + jego charakterystyka re-radiacji dla fali z aNB
  render_top/south.png   render 3D sceny ze ścieżkami propagacji

Geometria (widok z góry, oś x -> wschód, y -> północ):

                 y
                 ^      [ N: pierzeja północna, h=12 m ]  [ E: h=15 ]
                 |  +---+------------------------------+ RIS|
   [ A: blok 3p ]|  BTS ===== ulica główna (y=-8..8) =====> *  |
   [  h=10.5 m  ]|  +---+------------------------------+    |
                 |      [ B: narożnik h=18 m ]  | boczna | [ C: h=15 ]
                 |      [ zasłania ulicę boczną]| ulica  |
                 |                              |STREFA  |
                 |                              | CIENIA |
                 +------------------------------------------------> x

- aNB/BTS na dachu 3-piętrowego bloku A (maszt 2 m nad dachem), patrzy wzdłuż ulicy.
- RIS na maszcie w narożniku skrzyżowania (przed budynkiem E), widzi BTS (LoS)
  i boczną ulicę; normalna RIS = dwusieczna kierunków BTS i strefy cienia.
- Strefa cienia: boczna ulica x=40..52, y<-10 – zasłonięta od BTS budynkiem B.

Kolejne kroki skryptu (funkcja main):
  1) generuje geometrię (pliki PLY + XML Mitsuby) do ./scene/  (folder tymczasowy, nie w gicie)
  2) liczy mapę pokrycia i ścieżki BEZ RIS
  3) dodaje RIS, liczy to samo Z RIS
  4) zapisuje wykresy i render 3D do ./results/<data>.../
"""

import os
import struct
from pathlib import Path

# Windows bez GPU NVIDIA: Sionna liczy na CPU przez LLVM – wskaż Dr.Jit bibliotekę LLVM
if os.name == "nt" and "DRJIT_LIBLLVM_PATH" not in os.environ:
    for _p in (r"C:\Program Files\LLVM\bin\LLVM-C.dll",
               r"C:\Program Files (x86)\LLVM\bin\LLVM-C.dll"):
        if os.path.exists(_p):
            os.environ["DRJIT_LIBLLVM_PATH"] = _p
            break
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")   # wycisza logi TensorFlow

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, Camera, RIS
import sionna.rt.ris as _sionna_ris

# =============================================================================
# PARAMETRY – tu się bawisz
# =============================================================================
FREQ_HZ = 7.75e9
WAVELENGTH = 3e8 / FREQ_HZ            # ~3.87 cm

FLOOR_H = 3.5                          # wysokość kondygnacji [m]
BTS_MAST = 2.0                         # maszt nad dachem [m]
UE_H = 1.5                             # wysokość UE / płaszczyzny mapy [m]

# Budynki: nazwa -> (x0, x1, y0, y1, wysokość)
BUILDINGS = {
    "A_bts_block": (-50.0, -30.0, -15.0, 15.0, 3 * FLOOR_H),  # blok 3-piętrowy z aNB
    "N_north_row": (-20.0, 52.0, 8.0, 30.0, 12.0),
    "E_east":      (52.0, 90.0, -8.0, 30.0, 15.0),
    "B_corner":    (-20.0, 40.0, -50.0, -8.0, 18.0),           # zasłania boczną ulicę
    "C_southeast": (52.0, 90.0, -50.0, -8.0, 15.0),
}

BTS_POS = np.array([-31.0, 0.0, 3 * FLOOR_H + BTS_MAST])      # krawędź dachu bloku A
RIS_POS = np.array([51.0, 7.0, 6.0])                           # maszt w narożniku skrzyżowania
SHADOW_TARGET = np.array([46.0, -32.0, UE_H])                  # środek strefy cienia (cel RIS)
UE_POS = np.array([46.0, -35.0, UE_H])                         # testowy UE w cieniu

# RIS: elementy co lambda/2 (stała Sionny)
RIS_ROWS = 64                          # 64 * lambda/2 ~ 1.24 m (wiersze = pion)
RIS_COLS = 64                          # kolumny = poziom

# Profil RIS – skąd brać fazy elementów:
#   "gradient" – idealny reflektor anomalny BTS -> SHADOW_TARGET (liczony przez Sionnę)
#   "focusing" – soczewka skupiająca w SHADOW_TARGET (liczona przez Sionnę)
#   "angles"   – TWÓJ projekt: kąty padania/odbicia (RIS_DESIGN niżej)
#   "file"     – TWÓJ projekt: mapa faz z pliku CSV (RIS_PHASE_FILE)
#   "codebook" – TWÓJ RIS 1-bit 16 kol. x 8 wierszy z dane/codebook/ris_codebook.csv
RIS_PROFILE = "codebook"

# Codebook (RIS_PROFILE = "codebook"): kolumna "1" = faza 180°, "0" = 0°; wszystkie 8 wierszy jednakowo
RIS_CODEBOOK_FILE = None               # None = <repo>/dane/codebook/ris_codebook.csv
RIS_CODE = "auto"                      # "auto" = wybierz słowo dające najwięcej w kierunku celu,
                                       # albo kąt docelowy z codebooka (np. 30), albo kod "0011001100110011"
RIS_CB_ROWS, RIS_CB_COLS = 8, 16

# Rozstaw elementów RIS w długościach fali (Sionna standardowo: 0.5).
# 0.47 odtwarza kąty wiązek z codebooka (np. 31.8° dla kodu "30") – wpisz rzeczywisty pitch / lambda.
RIS_SPACING_WL = 0.47

# Orientacja RIS (normalna = kierunek, w który "patrzy" płyta):
#   None  -> automatycznie: dwusieczna kierunków RIS->BTS i RIS->cel
#   "bts" -> płyta patrzy prosto na BTS (padanie prostopadłe, θi = 0° – jak przy projekcie codebooka)
#   (azymut_deg, pochylenie_deg) -> azymut normalnej w świecie (0° = +x/wschód, 90° = +y/północ),
#                                   pochylenie > 0 = płyta pochylona w dół
# Uwaga: z RIS kierunek na cel jest ~78° od kierunku na BTS, a codebook sięga do ~57°.
# Przy "bts" najlepszy kod daje ~-12.6 dB w kierunku celu; obrót płyty o ~15° w stronę celu
# (azymut -160°) pozwala trafić kodem "40°" z ~-3.7 dB (przy -135° wystarczy zwykłe lustro).
RIS_NORMAL = (-160.0, 0.0)

# Projekt kątowy (RIS_PROFILE = "angles"), kąty w układzie RIS:
#   azymut  – w poziomie od normalnej, + w lewo patrząc z płyty na zewnątrz
#   elewacja – od poziomu, + w górę
RIS_DESIGN = {
    "inc_az_deg": 40.0, "inc_el_deg": 0.0,     # skąd przychodzi fala (kierunek na źródło)
    "ref_az_deg": -40.0, "ref_el_deg": 0.0,    # dokąd ma odbić
}

# Mapa faz z pliku (RIS_PROFILE = "file"): CSV, wiersze x kolumny, fazy w STOPNIACH,
# wiersz 0 = góra płyty, kolumna 0 = lewa krawędź (patrząc z płyty na zewnątrz).
# Wymiar pliku nadpisuje RIS_ROWS/RIS_COLS. Opcjonalnie amplitudy (0..1) w drugim CSV.
RIS_PHASE_FILE = "ris_phase.csv"
RIS_AMP_FILE = None                    # np. "ris_amp.csv"

# Kwantyzacja faz (realny RIS): None = ciągłe, 1 = 1-bit (0/180°), 2 = 2-bit, ...
RIS_PHASE_BITS = None

# Moc na wyjściu anteny aNB [dBm] (P_rx = P_tx + path gain)
TX_POWER_DBM = 50.0

# Antena aNB: 8x8 UPA, wzorzec 3GPP TR 38.901, pol. V
TX_ROWS, TX_COLS = 8, 8

# Solver
MAX_DEPTH = 5                          # maks. liczba odbić promienia
DIFFRACTION = True                     # dyfrakcja na krawędziach budynków (ugięcie fali za narożnik)
SAMPLES_PER_TX = 2 * 10**6             # Intel CPU – zwiększ do 1e7 dla gładszych map
CELL_SIZE = (1.0, 1.0)
RENDER_3D = True                       # render 3D sceny ze ścieżkami (kilka sekund na widok)
RENDER_RES = (1280, 800)
RENDER_SAMPLES = 64
RENDER_VIEWS = {                       # nazwa: (pozycja kamery, punkt, na który patrzy)
    "top":   ([20.0, -10.0, 220.0], [20.0, -9.9, 0.0]),
    "south": ([46.0, -115.0, 55.0], [46.0, -15.0, 0.0]),
}
RENDER_EXTRA_UE = [(46.0, -18.0, 1.5), (43.0, -26.0, 1.5),     # dodatkowe UE w bocznej ulicy
                   (49.0, -43.0, 1.5), (44.0, -48.0, 1.5)]     # (tylko do renderu ścieżek)
RM_CENTER = [20.0, -10.0, UE_H]
RM_SIZE = [150.0, 90.0]

# --- ścieżki (nie trzeba zmieniać) ---
HERE = Path(__file__).resolve().parent            # folder tego scenariusza
REPO_DIR = HERE.parents[1]                        # główny folder repozytorium (sionnaRT/)
SCENE_DIR = HERE / "scene"                        # geometria generowana przy każdym uruchomieniu
RESULTS_DIR = HERE / "results"         # każde uruchomienie -> nowy podfolder, stare wyniki zostają
OUT_DIR = RESULTS_DIR                  # ustawiane w main()
if RIS_CODEBOOK_FILE is None:
    RIS_CODEBOOK_FILE = REPO_DIR / "dane" / "codebook" / "ris_codebook.csv"


# =============================================================================
# 1) Generacja geometrii
# =============================================================================
def _box(x0, x1, y0, y1, z0, z1):
    """Prostopadłościan (budynek) jako siatka trójkątów: zwraca (wierzchołki [8,3], trójkąty [12,3])."""
    v = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=np.float32)
    # trójkąty z normalnymi na zewnątrz (CCW patrząc z zewnątrz)
    f = np.array([
        [0, 2, 1], [0, 3, 2],   # dół  (-z)
        [4, 5, 6], [4, 6, 7],   # góra (+z)
        [0, 1, 5], [0, 5, 4],   # -y
        [2, 3, 7], [2, 7, 6],   # +y
        [3, 0, 4], [3, 4, 7],   # -x
        [1, 2, 6], [1, 6, 5],   # +x
    ], dtype=np.int32)
    return v, f


def _quad(x0, x1, y0, y1, z=0.0):
    """Poziomy prostokąt (grunt) z 2 trójkątów, normalna w górę."""
    v = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], dtype=np.float32)
    f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)   # normalna +z
    return v, f


def _write_ply(path, v, f):
    """Zapisuje siatkę do binarnego pliku PLY (format, który czyta Mitsuba/Sionna)."""
    with open(path, "wb") as fh:
        fh.write((
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(v)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            f"element face {len(f)}\n"
            "property list uchar int vertex_indices\nend_header\n"
        ).encode("ascii"))
        fh.write(v.astype("<f4").tobytes())
        for tri in f:
            fh.write(struct.pack("<B3i", 3, *tri))


def build_scene_files():
    """Tworzy scenę z BUILDINGS: jeden PLY na budynek + grunt + scene.xml z materiałami ITU.
    Zwraca ścieżkę do scene.xml (do wczytania przez load_scene)."""
    (SCENE_DIR / "meshes").mkdir(parents=True, exist_ok=True)
    shapes = []
    for name, (x0, x1, y0, y1, h) in BUILDINGS.items():
        _write_ply(SCENE_DIR / "meshes" / f"{name}.ply", *_box(x0, x1, y0, y1, 0.0, h))
        shapes.append((name, "mat-itu_concrete"))
    _write_ply(SCENE_DIR / "meshes" / "ground.ply", *_quad(-70, 110, -70, 50))
    shapes.append(("ground", "mat-itu_medium_dry_ground"))

    # Sionna 0.x: materiał ITU wybierany po id BSDF-a ("mat-itu_<nazwa>")
    xml = ['<scene version="2.1.0">',
           '  <emitter type="constant"><rgb name="radiance" value="1.0 1.0 1.0"/></emitter>',
           '  <bsdf type="diffuse" id="mat-itu_concrete">',
           '    <rgb name="reflectance" value="0.54 0.54 0.54"/>',
           '  </bsdf>',
           '  <bsdf type="diffuse" id="mat-itu_medium_dry_ground">',
           '    <rgb name="reflectance" value="0.35 0.30 0.22"/>',
           '  </bsdf>']
    for name, mat in shapes:
        xml += [f'  <shape type="ply" id="{name}">',
                f'    <string name="filename" value="meshes/{name}.ply"/>',
                '    <boolean name="face_normals" value="true"/>',
                f'    <ref id="{mat}" name="bsdf"/>',
                '  </shape>']
    xml.append("</scene>")
    xml_path = SCENE_DIR / "scene.xml"
    xml_path.write_text("\n".join(xml))
    return xml_path


# =============================================================================
# Pomocnicze
# =============================================================================
def compute_radio_map(scene, use_ris):
    """Mapa pokrycia (ray shooting: SAMPLES_PER_TX promieni z aNB) na płaszczyźnie UE_H.
    Szybka dla dużego obszaru, ale mały RIS może trafić tylko w kilka promieni -> patrz zone_map_from_paths."""
    return scene.coverage_map(max_depth=MAX_DEPTH, num_samples=SAMPLES_PER_TX,
                              cm_cell_size=CELL_SIZE, cm_center=RM_CENTER, cm_size=RM_SIZE,
                              cm_orientation=[0.0, 0.0, 0.0],
                              los=True, reflection=True,
                              diffraction=DIFFRACTION, scattering=False,
                              ris=use_ris)


def compute_paths(scene, use_ris):
    """Dokładne ścieżki aNB -> każdy odbiornik w scenie (LoS + odbicia, opcjonalnie przez RIS)."""
    return scene.compute_paths(max_depth=MAX_DEPTH, los=True, reflection=True,
                               diffraction=DIFFRACTION, scattering=False, ris=use_ris)


def path_gain_db_from_paths(paths):
    """Łączny path gain [dB] (suma mocy ścieżek, średnia po antenach) i liczba ścieżek."""
    a, _ = paths.cir(ris=True)
    a = np.asarray(a.numpy())
    # a: [batch, num_rx, rx_ant, num_tx, tx_ant, num_paths, num_time_steps]
    p = np.sum(np.abs(a) ** 2, axis=5).mean()     # suma po ścieżkach, średnia po antenach
    return 10 * np.log10(p) if p > 0 else -np.inf, a.shape[5]


ZONE_GRID = dict(x=(36.0, 56.0), y=(-50.0, 10.0), step=1.0)   # siatka UE do mapy z PathSolvera


def zone_map_from_paths(scene, use_ris):
    """Path gain na siatce odbiorników (deterministycznie, przez compute_paths).
    Mapa pokrycia (ray shooting) nie widzi małego RIS – trafia w niego ~1 promień na miliony."""
    xs = np.arange(ZONE_GRID["x"][0], ZONE_GRID["x"][1] + 1e-6, ZONE_GRID["step"])
    ys = np.arange(ZONE_GRID["y"][0], ZONE_GRID["y"][1] + 1e-6, ZONE_GRID["step"])
    # 1) odbiornik w każdym punkcie siatki poza budynkami
    names = []
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            if any(b[0] <= x <= b[1] and b[2] <= y <= b[3] for b in BUILDINGS.values()):
                continue
            n = f"g_{j}_{i}"
            scene.add(Receiver(n, position=[float(x), float(y), UE_H]))
            names.append((n, j, i))
    # 2) pozostałe odbiorniki (np. "UE") chwilowo zdejmujemy, żeby kolejność wyników = kolejność siatki
    saved = [r for r in list(scene.receivers) if not r.startswith("g_")]
    rx_saved = {r: scene.receivers[r].position.numpy().tolist() for r in saved}
    for r in saved:
        scene.remove(r)
    # 3) ray tracing do wszystkich punktów naraz
    paths = compute_paths(scene, use_ris)
    a = np.asarray(paths.cir(ris=True)[0].numpy())        # [1, rx, rx_ant, tx, tx_ant, paths, t]
    pg = np.sum(np.abs(a) ** 2, axis=5).mean(axis=(2, 3, 4, 5))[0]
    # 4) wyniki do tablicy [ny, nx] (NaN = budynek), sprzątanie odbiorników
    out = np.full((len(ys), len(xs)), np.nan)
    for k, (n, j, i) in enumerate(names):
        out[j, i] = pg[k]
        scene.remove(n)
    for r, pos in rx_saved.items():
        scene.add(Receiver(r, position=pos))
    with np.errstate(divide="ignore"):
        return 10 * np.log10(out), xs, ys


def rm_to_db(rm):
    """Path gain z mapy pokrycia w dB, tablica [ny, nx] (-inf = brak sygnału)."""
    pg = np.asarray(rm.path_gain.numpy())[0]       # [ny, nx]
    with np.errstate(divide="ignore"):
        return 10 * np.log10(pg)


def rm_extent(rm):
    """Zakres osi mapy [xmin, xmax, ymin, ymax] do imshow + środki komórek [ny, nx, 3]."""
    cc = np.asarray(rm.cell_centers.numpy())       # [ny, nx, 3]
    dx, dy = CELL_SIZE
    return [cc[..., 0].min() - dx / 2, cc[..., 0].max() + dx / 2,
            cc[..., 1].min() - dy / 2, cc[..., 1].max() + dy / 2], cc


def draw_layout(ax):
    """Rysuje na osiach budynki (z wysokościami), aNB, RIS i testowego UE."""
    for name, (x0, x1, y0, y1, h) in BUILDINGS.items():
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="0.25", ec="k", lw=0.8, zorder=3))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, f"{name.split('_')[0]}\n{h:.1f} m",
                color="w", ha="center", va="center", fontsize=7, zorder=4, clip_on=True)
    ax.plot(*BTS_POS[:2], "^", c="red", ms=10, mec="k", zorder=5, label="aNB")
    ax.plot(*RIS_POS[:2], "s", c="cyan", ms=8, mec="k", zorder=5, label="RIS")
    ax.plot(*UE_POS[:2], "o", c="lime", ms=8, mec="k", zorder=5, label="UE (cień)")


# =============================================================================
# RIS – konfiguracja i diagram promieniowania
# =============================================================================
def _unit(v):
    """Wektor jednostkowy."""
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def _dir_from_angles(az_deg, el_deg):
    """Kierunek (wektor jednostkowy) z azymutu i elewacji w stopniach; x = azymut 0°, z = góra."""
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def _angles_from_dir(d):
    """Odwrotność _dir_from_angles: (azymut, elewacja) w stopniach."""
    d = _unit(d)
    return np.degrees(np.arctan2(d[1], d[0])), np.degrees(np.arcsin(np.clip(d[2], -1, 1)))


def _ris_rotation(ris):
    """Macierz obrotu układ RIS -> świat (Sionna: R = Rz(a) Ry(b) Rx(c)); kolumna 0 = normalna."""
    a, b, c = np.asarray(ris.orientation.numpy(), dtype=float)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rx = np.array([[1, 0, 0], [0, np.cos(c), -np.sin(c)], [0, np.sin(c), np.cos(c)]])
    return rz @ ry @ rx


def _ris_cell_yz(ris):
    """Pozycje komórek w układzie RIS (y = poziom, z = pion), kształt [rows, cols, 2],
    w tej samej kolejności co ris.phase_profile.values."""
    pos = np.asarray(ris.cell_positions.numpy(), dtype=float)
    return pos.reshape(ris.num_cols, ris.num_rows, 2).transpose(1, 0, 2)


def _to_sionna_layout(arr, yz):
    """Tablica [rows, cols] w konwencji 'wiersz 0 = góra, kolumna 0 = lewa' -> kolejność Sionny."""
    if yz[0, 0, 1] < yz[-1, 0, 1]:      # w Sionnie wiersz 0 jest na dole
        arr = arr[::-1, :]
    if yz[0, 0, 0] < yz[0, -1, 0]:      # w Sionnie kolumna 0 jest po prawej (mniejsze y)
        arr = arr[:, ::-1]
    return np.ascontiguousarray(arr)


def _af_gain_db(phase, amp, yz, d_i, dirs):
    """Poziom re-radiacji RIS względem idealnego skupienia (0 dB) w kierunkach dirs [N,3] (układ RIS),
    dla fali padającej z kierunku d_i (wektor od RIS do źródła)."""
    k0 = 2 * np.pi / WAVELENGTH
    yz = yz.reshape(-1, 2)
    a = amp.reshape(-1)
    w = a * np.exp(1j * (phase.reshape(-1) + k0 * (d_i[1] * yz[:, 0] + d_i[2] * yz[:, 1])))
    dirs = np.atleast_2d(dirs)
    af = np.empty(len(dirs))
    for s in range(0, len(dirs), 2000):
        d = dirs[s:s + 2000]
        steer = np.exp(1j * k0 * (np.outer(d[:, 1], yz[:, 0]) + np.outer(d[:, 2], yz[:, 1])))
        af[s:s + 2000] = np.abs(steer @ w)
    return 20 * np.log10(np.maximum(af / a.sum(), 1e-6))


def load_codebook():
    """Zwraca listę (kąt_docelowy, kod, kąt_wiązki, poziom_dB) z CSV (separator ';')."""
    cb = []
    for line in Path(RIS_CODEBOOK_FILE).read_text(encoding="utf-8").splitlines()[1:]:
        if line.strip():
            t, code, beam, lvl, *_ = line.split(";")
            cb.append((float(t), code.strip(), float(beam), float(lvl)))
    return cb


def _code_to_phase(code, yz):
    """Słowo kodowe "0011..." (16 kolumn) -> mapa faz [8, 16] w radianach, w kolejności komórek Sionny."""
    if len(code) != RIS_CB_COLS or set(code) - {"0", "1"}:
        raise ValueError(f"Kod '{code}' musi mieć {RIS_CB_COLS} znaków 0/1")
    cols = np.array([np.pi if c == "1" else 0.0 for c in code])      # kolumna 1 = lewa
    return _to_sionna_layout(np.tile(cols, (RIS_CB_ROWS, 1)), yz)


def _patch_ris_spacing():
    """Sionna 0.19 ma rozstaw RIS na sztywno = lambda/2; podmieniamy na RIS_SPACING_WL * lambda."""
    if RIS_SPACING_WL == 0.5:
        return
    import tensorflow as tf

    def spacing(self):
        wl = _sionna_ris.scene.Scene().wavelength
        return tf.cast(wl, self._rdtype) * tf.cast(RIS_SPACING_WL, self._rdtype)

    for cls in (_sionna_ris.DiscreteProfile, _sionna_ris.ProfileInterpolator, _sionna_ris.RIS):
        cls.spacing = property(spacing)


def setup_ris(scene):
    """Dodaje RIS do sceny: rozmiar, położenie, orientacja (RIS_NORMAL) i profil fazy (RIS_PROFILE).
    Drukuje geometrię w układzie RIS (kąty na aNB i na cel) – przydatne przy projektowaniu.
    Zwraca obiekt RIS."""
    import tensorflow as tf
    _patch_ris_spacing()

    # --- rozmiar płyty (zależy od profilu) ---
    rows, cols = RIS_ROWS, RIS_COLS
    phase_file = amp_file = None
    if RIS_PROFILE == "codebook":
        rows, cols = RIS_CB_ROWS, RIS_CB_COLS
    if RIS_PROFILE == "file":
        phase_file = np.loadtxt(HERE / RIS_PHASE_FILE, delimiter=",", ndmin=2)
        rows, cols = phase_file.shape
        if RIS_AMP_FILE:
            amp_file = np.loadtxt(HERE / RIS_AMP_FILE, delimiter=",", ndmin=2)
            assert amp_file.shape == phase_file.shape, "CSV amplitud musi mieć wymiar jak CSV faz"

    # --- położenie i orientacja ---
    to_bts, to_tgt = _unit(BTS_POS - RIS_POS), _unit(SHADOW_TARGET - RIS_POS)
    if RIS_NORMAL is None or RIS_NORMAL == "bts":
        normal = _unit(to_bts + to_tgt) if RIS_NORMAL is None else to_bts   # dwusieczna / na BTS
        ris = RIS(name="ris", position=RIS_POS.tolist(), num_rows=rows, num_cols=cols,
                  look_at=(RIS_POS + normal).tolist())
    else:
        az, tilt = np.radians(RIS_NORMAL[0]), np.radians(RIS_NORMAL[1])
        ris = RIS(name="ris", position=RIS_POS.tolist(), num_rows=rows, num_cols=cols,
                  orientation=[float(az), float(tilt), 0.0])
    scene.add(ris)

    R = _ris_rotation(ris)
    yz = _ris_cell_yz(ris)
    k0 = 2 * np.pi / WAVELENGTH

    # --- profil fazy wg RIS_PROFILE ---
    if RIS_PROFILE == "focusing":
        ris.focusing_lens(BTS_POS.tolist(), SHADOW_TARGET.tolist())
    elif RIS_PROFILE == "gradient":
        ris.phase_gradient_reflector(BTS_POS.tolist(), SHADOW_TARGET.tolist())
    elif RIS_PROFILE == "angles":
        d_i = _dir_from_angles(RIS_DESIGN["inc_az_deg"], RIS_DESIGN["inc_el_deg"])
        d_r = _dir_from_angles(RIS_DESIGN["ref_az_deg"], RIS_DESIGN["ref_el_deg"])
        s = d_i + d_r                                        # warunek: faza + k0 (d_i + d_r)·p = const
        phases = -k0 * (s[1] * yz[..., 0] + s[2] * yz[..., 1])
        ris.phase_profile.values = tf.constant(phases[None], tf.float32)
        ris.amplitude_profile.values = tf.ones([1, rows, cols], tf.float32)
    elif RIS_PROFILE == "file":
        phases = _to_sionna_layout(np.radians(phase_file), yz)
        ris.phase_profile.values = tf.constant(phases[None], tf.float32)
        amps = np.ones_like(phases) if amp_file is None else _to_sionna_layout(amp_file, yz)
        ris.amplitude_profile.values = tf.constant(amps[None], tf.float32)
    elif RIS_PROFILE == "codebook":
        cb = load_codebook()
        d_i, d_t = R.T @ to_bts, R.T @ to_tgt
        print(f"   codebook: {RIS_CODEBOOK_FILE}")
        print("     cel_cb  kod               wiązka(θi=0)  poziom w kierunku celu (ta geometria)")
        best = None
        for t, code, beam, _ in cb:
            g = _af_gain_db(_code_to_phase(code, yz), np.ones((rows, cols)), yz, d_i, d_t)[0]
            print(f"     {t:5.0f}°  {code}  ±{beam:5.1f}°       {g:6.1f} dB")
            if best is None or g > best[1]:
                best = (code, g, t)
        if RIS_CODE == "auto":
            code = best[0]
            print(f"   -> wybrano automatycznie: {code} (cel_cb {best[2]:.0f}°, {best[1]:.1f} dB)")
        elif isinstance(RIS_CODE, (int, float)):
            code = next(c for t, c, *_ in cb if t == RIS_CODE)
            print(f"   -> kod dla celu {RIS_CODE}°: {code}")
        else:
            code = str(RIS_CODE)
            print(f"   -> kod ręczny: {code}")
        setup_ris.code = code
        ris.phase_profile.values = tf.constant(_code_to_phase(code, yz)[None], tf.float32)
        ris.amplitude_profile.values = tf.ones([1, rows, cols], tf.float32)
    else:
        raise ValueError(f"Nieznany RIS_PROFILE: {RIS_PROFILE}")

    # --- opcjonalna kwantyzacja faz (np. 1-bit = tylko 0°/180°) ---
    if RIS_PHASE_BITS:
        step = 2 * np.pi / 2 ** RIS_PHASE_BITS
        ph = np.asarray(ris.phase_profile.values.numpy())
        ris.phase_profile.values = tf.constant(np.round(ph / step) * step, tf.float32)

    # --- raport geometrii w układzie RIS ---
    az_b, el_b = _angles_from_dir(R.T @ to_bts)
    az_t, el_t = _angles_from_dir(R.T @ to_tgt)
    n_az, n_el = _angles_from_dir(R[:, 0])
    print(f"   RIS {rows}x{cols} ({cols*WAVELENGTH*RIS_SPACING_WL:.2f} m poziomo x {rows*WAVELENGTH*RIS_SPACING_WL:.2f} m pionowo), "
          f"profil: {RIS_PROFILE}, kwantyzacja: {RIS_PHASE_BITS or 'brak'}")
    print(f"   normalna RIS w świecie: azymut {n_az:.1f}°, elewacja {n_el:.1f}°")
    print(f"   w układzie RIS:  kierunek na BTS: az {az_b:+.1f}°, el {el_b:+.1f}°")
    print(f"                    kierunek na cel: az {az_t:+.1f}°, el {el_t:+.1f}°")
    if RIS_PROFILE == "angles":
        print("   (wpisz te kąty do RIS_DESIGN, jeśli chcesz trafić w cel z obecnej geometrii)")
    return ris


def plot_ris_pattern(ris, filename):
    """Diagram re-radiacji RIS (czynnik szyku) dla fali padającej z kierunku BTS."""
    R = _ris_rotation(ris)
    yz = _ris_cell_yz(ris)
    ph = np.asarray(ris.phase_profile.values.numpy())[0]
    amp = np.asarray(ris.amplitude_profile.values.numpy())[0]

    d_i = R.T @ _unit(BTS_POS - RIS_POS)
    d_t = R.T @ _unit(SHADOW_TARGET - RIS_POS)
    d_spec = np.array([d_i[0], -d_i[1], -d_i[2]])            # odbicie lustrzane (zwykła ściana)

    az = np.arange(-90.0, 90.5, 0.5)
    el = np.arange(-60.0, 60.5, 0.5)
    AZ, EL = np.meshgrid(np.radians(az), np.radians(el))
    dirs = np.stack([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)], -1).reshape(-1, 3)

    gain = _af_gain_db(ph, amp, yz, d_i, dirs).reshape(EL.shape)   # 0 dB = idealne skupienie

    i_pk = np.unravel_index(np.argmax(gain), gain.shape)
    pk_az, pk_el = az[i_pk[1]], el[i_pk[0]]
    t_az, t_el = _angles_from_dir(d_t)
    s_az, s_el = _angles_from_dir(d_spec)
    i_t = (np.abs(el - t_el).argmin(), np.abs(az - t_az).argmin())
    print(f"   diagram RIS: maksimum wiązki az {pk_az:+.1f}°, el {pk_el:+.1f}° ({gain[i_pk]:.1f} dB), "
          f"cel az {t_az:+.1f}°, el {t_el:+.1f}° -> poziom w kierunku celu {gain[i_t]:.1f} dB")

    fig, axs = plt.subplots(1, 3, figsize=(19, 5), constrained_layout=True)
    ph_view = _to_sionna_layout(ph, yz)                       # ta sama konwencja co plik CSV
    im = axs[0].imshow(np.degrees(np.mod(ph_view, 2 * np.pi)), cmap="twilight", vmin=0, vmax=360)
    axs[0].set_title("Profil fazy RIS [°] (konwencja jak w CSV)")
    axs[0].set_xlabel("kolumna"); axs[0].set_ylabel("wiersz")
    fig.colorbar(im, ax=axs[0])

    im = axs[1].imshow(gain, origin="lower", extent=[az[0], az[-1], el[0], el[-1]],
                       cmap="magma", vmin=-40, vmax=0, aspect="auto")
    for (a, e), m, c, lab in [((t_az, t_el), "x", "lime", "cel"), ((s_az, s_el), "+", "cyan", "lustrzane"),
                              ((pk_az, pk_el), "o", "w", "maksimum")]:
        axs[1].plot(a, e, m, c=c, ms=10, mew=2, mfc="none", label=lab)
    axs[1].invert_xaxis()                                     # + az = lewo
    axs[1].set_title("Re-radiacja RIS (fala z BTS) [dB]")
    axs[1].set_xlabel("azymut w układzie RIS [°]"); axs[1].set_ylabel("elewacja [°]")
    axs[1].legend(loc="lower left", fontsize=8)
    fig.colorbar(im, ax=axs[1])

    axs[2].plot(az, gain[i_t[0]], lw=1.2)
    axs[2].axvline(t_az, c="g", ls="--", label="cel")
    axs[2].axvline(s_az, c="c", ls=":", label="lustrzane")
    axs[2].set_ylim(-50, 2); axs[2].invert_xaxis(); axs[2].grid(alpha=0.3)
    axs[2].set_title(f"Przekrój poziomy przy el = {el[i_t[0]]:.1f}°")
    axs[2].set_xlabel("azymut w układzie RIS [°]"); axs[2].set_ylabel("dB"); axs[2].legend()
    fig.savefig(filename, dpi=130)
    plt.close(fig)
    print(f"Zapisano {filename}")


def plot_zone(z_off, z_on, xs, ys, filename):
    """Wykres strefy cienia (shadow_zone_paths.png): moc bez RIS | moc z RIS | zysk RIS.
    z_off / z_on – path gain [dB] z zone_map_from_paths. Drukuje też statystyki strefy."""
    st = ZONE_GRID["step"]
    ext = [xs[0] - st / 2, xs[-1] + st / 2, ys[0] - st / 2, ys[-1] + st / 2]
    shadow = (xs[None, :] > 40) & (xs[None, :] < 52) & (ys[:, None] < -10)
    for lab, z in [("bez RIS", z_off), ("z RIS  ", z_on)]:
        v = z[shadow & np.isfinite(z)]
        cov = 100 * np.isfinite(z[shadow]).mean()
        med = np.median(v) if v.size else -np.inf
        print(f"   strefa cienia (PathSolver) {lab}: mediana PG = {med:7.1f} dB "
              f"-> P_rx = {med + TX_POWER_DBM:6.1f} dBm, punkty z sygnałem: {cov:5.1f} %")
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    p_off, p_on = z_off + TX_POWER_DBM, z_on + TX_POWER_DBM          # dBm
    # zakres skali dopasowany do danych (pasma co 3 dB)
    # zakres liczony ze strefy cienia – ulica główna (dużo mocniejsza) wychodzi poza skalę ("więcej niż")
    allv = np.concatenate([p_off[shadow & np.isfinite(p_off)], p_on[shadow & np.isfinite(p_on)]])
    STEP = 3.0
    lo = np.floor(np.percentile(allv, 1) / STEP) * STEP
    hi = np.ceil(np.percentile(allv, 99) / STEP) * STEP
    levels = np.arange(lo, hi + STEP, STEP)
    cmap = plt.get_cmap("turbo", len(levels) - 1).copy()
    cmap.set_bad("0.85")                                              # brak sygnału = jasnoszary
    cmap.set_under("#1b0c41")
    cmap.set_over("#ffffff")
    norm = BoundaryNorm(levels, cmap.N)

    ue_i, ue_j = np.abs(xs - UE_POS[0]).argmin(), np.abs(ys - UE_POS[1]).argmin()

    def fmt(v):
        return f"{v:.1f} dBm" if np.isfinite(v) else "brak sygnału"

    fig, axs = plt.subplots(1, 3, figsize=(15, 9), gridspec_kw=dict(wspace=0.35))
    for ax, p, t in [(axs[0], p_off, "BEZ RIS"), (axs[1], p_on, "Z RIS")]:
        im = ax.imshow(np.where(np.isfinite(p), p, np.nan), origin="lower", extent=ext,
                       cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_title(f"Moc odbierana – {t}\nP_tx = {TX_POWER_DBM:.0f} dBm", fontsize=12)
        ax.annotate(f"UE: {fmt(p[ue_j, ue_i])}", UE_POS[:2], xytext=(46.0, -44.0),
                    fontsize=10, fontweight="bold", ha="center", zorder=10,
                    bbox=dict(boxstyle="round", fc="w", ec="k", alpha=0.9),
                    arrowprops=dict(arrowstyle="->"))
    cb = fig.colorbar(im, ax=axs[:2], orientation="horizontal", fraction=0.05, pad=0.08,
                      ticks=levels, extend="both")
    cb.set_label(f"P_rx [dBm]  (szare = brak sygnału, białe = powyżej {hi:.0f} dBm)", fontsize=11)

    # zysk: tylko tam, gdzie sygnał był w obu przypadkach; nowy zasięg osobnym kolorem
    both = np.isfinite(p_off) & np.isfinite(p_on)
    new = ~np.isfinite(p_off) & np.isfinite(p_on)
    gain = np.where(both, p_on - p_off, np.nan)
    gmax = max(3.0, np.ceil(np.nanmax(np.abs(gain)) if both.any() else 3.0))
    gcmap = plt.get_cmap("RdBu_r").copy()
    gcmap.set_bad("0.85")
    axs[2].imshow(gain, origin="lower", extent=ext, cmap=gcmap, vmin=-gmax, vmax=gmax,
                  interpolation="nearest")
    axs[2].imshow(np.where(new, 1.0, np.nan), origin="lower", extent=ext,
                  cmap=ListedColormap(["#1a9850"]), interpolation="nearest")
    axs[2].set_title("Zysk RIS\n(zielone = nowy zasięg dzięki RIS)", fontsize=12)
    gcb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-gmax, gmax), gcmap), ax=axs[2],
                       orientation="horizontal", fraction=0.05, pad=0.08)
    gcb.set_label("zmiana P_rx [dB]\n(gdzie sygnał już był)", fontsize=11)
    axs[2].legend(handles=[Patch(fc="#1a9850", label=f"nowy zasięg: {new.sum()} pkt"),
                           Patch(fc="0.85", label="brak sygnału")], loc="lower left", fontsize=9)
    for ax in axs:
        draw_layout(ax)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    fig.savefig(filename, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Zapisano {filename}")


# =============================================================================
# Main
# =============================================================================
def main():
    """Cały przebieg symulacji – kolejne kroki opisane w nagłówku pliku."""
    global OUT_DIR
    from datetime import datetime
    # nowy folder na wyniki tego uruchomienia (nazwa: data_profil_moc)
    tag = RIS_PROFILE if RIS_PROFILE != "codebook" else f"codebook_{RIS_CODE}"
    tag += f"_{TX_POWER_DBM:.0f}dBm"
    OUT_DIR = RESULTS_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S}_{tag}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Wyniki -> {OUT_DIR}")

    print("1) Generuję geometrię…")
    xml_path = build_scene_files()
    scene = load_scene(str(xml_path))
    scene.frequency = FREQ_HZ
    scene.synthetic_array = True
    print(f"   f = {FREQ_HZ/1e9:.2f} GHz, lambda = {WAVELENGTH*100:.2f} cm")

    # --- aNB ---
    scene.tx_array = PlanarArray(num_rows=TX_ROWS, num_cols=TX_COLS,
                                 vertical_spacing=0.5, horizontal_spacing=0.5,
                                 pattern="tr38901", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5,
                                 horizontal_spacing=0.5, pattern="iso", polarization="V")
    # wiązka aNB skierowana na RIS (broadside, bez dodatkowego precodingu)
    scene.add(Transmitter("aNB", position=BTS_POS.tolist(), look_at=RIS_POS.tolist(),
                          power_dbm=TX_POWER_DBM))
    print(f"   P_tx (wyjście anteny aNB) = {TX_POWER_DBM:.1f} dBm ({10**(TX_POWER_DBM/10)/1000:.0f} W)")
    scene.add(Receiver("UE", position=UE_POS.tolist()))

    # --- BEZ RIS ---
    print("2) Mapa pokrycia BEZ RIS…")
    rm_off = compute_radio_map(scene, use_ris=False)
    paths_off = compute_paths(scene, use_ris=False)
    g_off, n_off = path_gain_db_from_paths(paths_off)
    print("   mapa strefy cienia (PathSolver) BEZ RIS…")
    zone_off, zx, zy = zone_map_from_paths(scene, use_ris=False)

    # --- RIS ---
    ris = setup_ris(scene)
    plot_ris_pattern(ris, OUT_DIR / "ris_pattern.png")

    print("3) Mapa pokrycia Z RIS…")
    rm_on = compute_radio_map(scene, use_ris=True)
    paths_on = compute_paths(scene, use_ris=True)
    g_on, n_on = path_gain_db_from_paths(paths_on)
    print("   mapa strefy cienia (PathSolver) Z RIS…")
    zone_on, _, _ = zone_map_from_paths(scene, use_ris=True)
    plot_zone(zone_off, zone_on, zx, zy, OUT_DIR / "shadow_zone_paths.png")

    # --- Wyniki liczbowe ---
    db_off, db_on = rm_to_db(rm_off), rm_to_db(rm_on)
    ext, cc = rm_extent(rm_on)
    zone = (cc[..., 0] > 40) & (cc[..., 0] < 52) & (cc[..., 1] < -10) & (cc[..., 1] > -50)

    def zone_stats(db):
        v = db[zone]
        finite = np.isfinite(v)
        return (np.median(v[finite]) if finite.any() else -np.inf), 100 * finite.mean()

    m_off, cov_off = zone_stats(db_off)
    m_on, cov_on = zone_stats(db_on)
    print("\n================ WYNIKI ================")
    print(f"UE @ {UE_POS.tolist()}:")
    print(f"  bez RIS: path gain = {g_off:7.1f} dB -> P_rx = {g_off + TX_POWER_DBM:6.1f} dBm  ({n_off} ścieżek)")
    print(f"  z RIS:   path gain = {g_on:7.1f} dB -> P_rx = {g_on + TX_POWER_DBM:6.1f} dBm  ({n_on} ścieżek)")
    print(f"  zysk z RIS:          {g_on - g_off:+7.1f} dB")
    print("Strefa cienia (boczna ulica) – z mapy pokrycia (mały RIS może być tu niewidoczny,")
    print("  wtedy patrz shadow_zone_paths.png):")
    print(f"  bez RIS: mediana PG = {m_off:7.1f} dB, komórki z sygnałem: {cov_off:5.1f} %")
    print(f"  z RIS:   mediana PG = {m_on:7.1f} dB, komórki z sygnałem: {cov_on:5.1f} %")
    print("========================================\n")

    # --- Wykresy 2D ---
    from matplotlib.colors import BoundaryNorm
    p_off, p_on = db_off + TX_POWER_DBM, db_on + TX_POWER_DBM        # dBm
    fin = np.concatenate([p_off[np.isfinite(p_off)], p_on[np.isfinite(p_on)]])
    STEP = 5.0
    lo = np.floor(np.percentile(fin, 2) / STEP) * STEP
    hi = np.ceil(np.percentile(fin, 99.5) / STEP) * STEP
    levels = np.arange(lo, hi + STEP, STEP)
    cmap = plt.get_cmap("turbo", len(levels) - 1).copy()
    cmap.set_bad("0.85"); cmap.set_under("#1b0c41"); cmap.set_over("#ffffff")
    norm = BoundaryNorm(levels, cmap.N)
    fig, axs = plt.subplots(1, 3, figsize=(20, 6.5), constrained_layout=True)
    for ax, p, title in [(axs[0], p_off, "BEZ RIS"), (axs[1], p_on, "Z RIS")]:
        im = ax.imshow(np.where(np.isfinite(p), p, np.nan), origin="lower", extent=ext,
                       cmap=cmap, norm=norm, interpolation="nearest")
        draw_layout(ax)
        ax.set_title(f"Moc odbierana – {title} (mapa pokrycia)\n"
                     f"P_tx = {TX_POWER_DBM:.0f} dBm @ {FREQ_HZ/1e9:.2f} GHz")
    cb = fig.colorbar(im, ax=axs[:2], orientation="horizontal", ticks=levels, extend="both",
                      fraction=0.06, pad=0.02)
    cb.set_label("P_rx [dBm]  (szare = brak sygnału)")
    both = np.isfinite(p_off) & np.isfinite(p_on)
    with np.errstate(invalid="ignore"):
        diff = np.where(both, p_on - p_off, np.nan)
    gmax = max(3.0, float(np.ceil(np.nanmax(np.abs(diff))))) if both.any() else 3.0
    gcmap = plt.get_cmap("RdBu_r").copy(); gcmap.set_bad("0.85")
    im = axs[2].imshow(diff, origin="lower", extent=ext, cmap=gcmap, vmin=-gmax, vmax=gmax,
                       interpolation="nearest")
    new = ~np.isfinite(p_off) & np.isfinite(p_on)
    if new.any():
        axs[2].imshow(np.where(new, 1.0, np.nan), origin="lower", extent=ext,
                      cmap=matplotlib.colors.ListedColormap(["#1a9850"]), interpolation="nearest")
    draw_layout(axs[2])
    axs[2].set_title("Zysk RIS [dB] (z RIS − bez RIS)\nzielone = nowy zasięg")
    fig.colorbar(im, ax=axs[2], orientation="horizontal", fraction=0.06, pad=0.02, label="dB")
    for ax in axs:
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_aspect("equal")
    axs[0].legend(loc="upper left", fontsize=8)
    fig.savefig(OUT_DIR / "radio_maps.png", dpi=150)
    print(f"Zapisano {OUT_DIR / 'radio_maps.png'}")

    # --- Render 3D: scena + ścieżki z RIS do kilku UE w bocznej ulicy ---
    if RENDER_3D:
        render_3d(scene)


def render_3d(scene):
    """Render 3D sceny ze ścieżkami (przez RIS) do UE i do kilku dodatkowych UE w bocznej ulicy.
    Widoki kamery: RENDER_VIEWS. Błąd renderu nie przerywa skryptu."""
    print("4) Render 3D…")
    try:
        extra = []
        for k, p in enumerate(RENDER_EXTRA_UE):
            n = f"ue_r{k}"
            scene.add(Receiver(n, position=list(p)))
            extra.append(n)
        paths = compute_paths(scene, use_ris=True)
        for name, (pos, look_at) in RENDER_VIEWS.items():
            scene.add(Camera(f"cam_{name}", position=pos, look_at=look_at))
            fn = OUT_DIR / f"render_{name}.png"
            # bez nakładki mapy pokrycia – na CPU zawiesza render na dziesiątki minut
            scene.render_to_file(camera=f"cam_{name}", filename=str(fn), paths=paths,
                                 num_samples=RENDER_SAMPLES, resolution=RENDER_RES)
            print(f"Zapisano {fn}")
        for n in extra:
            scene.remove(n)
    except Exception as e:  # render nie jest krytyczny
        print(f"[info] render 3D pominięty: {e}")


if __name__ == "__main__":
    main()
