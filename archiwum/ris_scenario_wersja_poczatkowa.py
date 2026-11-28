"""
Sionna RT – scenariusz aNB (6G) @ 7.75 GHz z RIS doświetlającym strefę cienia.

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

Skrypt:
  1) generuje geometrię (PLY + XML Mitsuba) do ./scene/
  2) liczy mapę pokrycia BEZ RIS i Z RIS + mapę zysku (różnica dB)
  3) liczy ścieżki do UE w strefie cienia (z RIS / bez RIS)
  4) zapisuje wykresy do ./results/

Uruchomienie:  python ris_scenario.py
"""

import inspect
import os
import struct
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import sionna.rt as rt
from sionna.rt import (
    load_scene, PlanarArray, Transmitter, Receiver, Camera,
    PathSolver, RadioMapSolver,
)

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

# RIS generyczny: elementy co lambda/2 (domyślnie w Sionnie)
RIS_ROWS = 64                          # 64 * lambda/2 ~ 1.24 m
RIS_COLS = 64
RIS_PROFILE = "gradient"               # "gradient" (anomalous reflector) lub "focusing"

# Antena aNB: 8x8 UPA, wzorzec 3GPP TR 38.901, pol. V
TX_ROWS, TX_COLS = 8, 8

# Solver
MAX_DEPTH = 5
SAMPLES_PER_TX = 2 * 10**6             # Intel CPU – zwiększ do 1e7 dla gładszych map
CELL_SIZE = (1.0, 1.0)
RM_CENTER = [20.0, -10.0, UE_H]
RM_SIZE = [150.0, 90.0]

HERE = Path(__file__).resolve().parent
SCENE_DIR = HERE / "scene"
OUT_DIR = HERE / "results"


# =============================================================================
# 1) Generacja geometrii
# =============================================================================
def _box(x0, x1, y0, y1, z0, z1):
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
    v = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], dtype=np.float32)
    f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)   # normalna +z
    return v, f


def _write_ply(path, v, f):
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
    (SCENE_DIR / "meshes").mkdir(parents=True, exist_ok=True)
    shapes = []
    for name, (x0, x1, y0, y1, h) in BUILDINGS.items():
        _write_ply(SCENE_DIR / "meshes" / f"{name}.ply", *_box(x0, x1, y0, y1, 0.0, h))
        shapes.append((name, "mat-itu_concrete"))
    _write_ply(SCENE_DIR / "meshes" / "ground.ply", *_quad(-70, 110, -70, 50))
    shapes.append(("ground", "mat-itu_medium_dry_ground"))

    xml = ['<scene version="2.1.0">',
           '  <bsdf type="itu-radio-material" id="mat-itu_concrete">',
           '    <string name="type" value="concrete"/>',
           '    <float name="thickness" value="0.3"/>',
           '  </bsdf>',
           '  <bsdf type="itu-radio-material" id="mat-itu_medium_dry_ground">',
           '    <string name="type" value="medium_dry_ground"/>',
           '    <float name="thickness" value="1.0"/>',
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
def _call(solver, scene, **kwargs):
    """Wywołuje solver, przekazując tylko argumenty obsługiwane przez daną wersję Sionny."""
    sig = inspect.signature(solver.__call__).parameters
    accepted = {k: v for k, v in kwargs.items() if k in sig}
    dropped = set(kwargs) - set(accepted)
    if dropped:
        print(f"  [info] {type(solver).__name__} nie obsługuje: {sorted(dropped)} – pomijam")
    return solver(scene, **accepted)


def compute_radio_map(scene, use_ris):
    return _call(RadioMapSolver(), scene,
                 max_depth=MAX_DEPTH, samples_per_tx=SAMPLES_PER_TX,
                 cell_size=CELL_SIZE, center=RM_CENTER, size=RM_SIZE,
                 orientation=[0.0, 0.0, 0.0],
                 los=True, specular_reflection=True,
                 diffuse_reflection=False, refraction=False,
                 ris=use_ris)


def compute_paths(scene, use_ris):
    return _call(PathSolver(), scene,
                 max_depth=MAX_DEPTH, los=True, specular_reflection=True,
                 diffuse_reflection=False, refraction=False,
                 synthetic_array=True, ris=use_ris)


def path_gain_db_from_paths(paths):
    a, _ = paths.cir(out_type="numpy")
    # a: [num_rx, rx_ant, num_tx, tx_ant, num_paths, num_time_steps]
    p = np.sum(np.abs(a) ** 2, axis=4).mean()     # suma po ścieżkach, średnia po antenach
    return 10 * np.log10(p) if p > 0 else -np.inf, a.shape[4]


def rm_to_db(rm):
    pg = np.asarray(rm.path_gain.numpy())[0]       # [ny, nx]
    with np.errstate(divide="ignore"):
        return 10 * np.log10(pg)


def rm_extent(rm):
    cc = np.asarray(rm.cell_centers.numpy())       # [ny, nx, 3]
    dx, dy = CELL_SIZE
    return [cc[..., 0].min() - dx / 2, cc[..., 0].max() + dx / 2,
            cc[..., 1].min() - dy / 2, cc[..., 1].max() + dy / 2], cc


def draw_layout(ax):
    for name, (x0, x1, y0, y1, h) in BUILDINGS.items():
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="0.25", ec="k", lw=0.8, zorder=3))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, f"{name.split('_')[0]}\n{h:.1f} m",
                color="w", ha="center", va="center", fontsize=7, zorder=4)
    ax.plot(*BTS_POS[:2], "^", c="red", ms=10, mec="k", zorder=5, label="aNB")
    ax.plot(*RIS_POS[:2], "s", c="cyan", ms=8, mec="k", zorder=5, label="RIS")
    ax.plot(*UE_POS[:2], "o", c="lime", ms=8, mec="k", zorder=5, label="UE (cień)")


# =============================================================================
# Main
# =============================================================================
def main():
    if not hasattr(rt, "RIS"):
        raise RuntimeError("Ta wersja sionna-rt nie ma klasy RIS – zrób: pip install -U sionna-rt (>= 1.1)")
    OUT_DIR.mkdir(exist_ok=True)

    print("1) Generuję geometrię…")
    xml_path = build_scene_files()
    scene = load_scene(str(xml_path), merge_shapes=False)
    scene.frequency = FREQ_HZ
    print(f"   f = {FREQ_HZ/1e9:.2f} GHz, lambda = {WAVELENGTH*100:.2f} cm")

    # --- aNB ---
    scene.tx_array = PlanarArray(num_rows=TX_ROWS, num_cols=TX_COLS,
                                 vertical_spacing=0.5, horizontal_spacing=0.5,
                                 pattern="tr38901", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    # wiązka aNB skierowana na RIS (broadside, bez dodatkowego precodingu)
    scene.add(Transmitter("aNB", position=BTS_POS.tolist(), look_at=RIS_POS.tolist()))
    scene.add(Receiver("UE", position=UE_POS.tolist()))

    # --- BEZ RIS ---
    print("2) Mapa pokrycia BEZ RIS…")
    rm_off = compute_radio_map(scene, use_ris=False)
    paths_off = compute_paths(scene, use_ris=False)
    g_off, n_off = path_gain_db_from_paths(paths_off)

    # --- RIS ---
    to_bts = (BTS_POS - RIS_POS) / np.linalg.norm(BTS_POS - RIS_POS)
    to_tgt = (SHADOW_TARGET - RIS_POS) / np.linalg.norm(SHADOW_TARGET - RIS_POS)
    normal = (to_bts + to_tgt) / np.linalg.norm(to_bts + to_tgt)   # dwusieczna
    inc = np.degrees(np.arccos(np.dot(normal, to_bts)))
    ris = rt.RIS(name="ris", position=RIS_POS.tolist(),
                 num_rows=RIS_ROWS, num_cols=RIS_COLS,
                 look_at=(RIS_POS + normal).tolist())
    scene.add(ris)
    if RIS_PROFILE == "focusing":
        ris.focusing_lens(BTS_POS.tolist(), SHADOW_TARGET.tolist())
    else:
        ris.phase_gradient_reflector(BTS_POS.tolist(), SHADOW_TARGET.tolist())
    print(f"   RIS {RIS_ROWS}x{RIS_COLS} ({RIS_ROWS*WAVELENGTH/2:.2f} x {RIS_COLS*WAVELENGTH/2:.2f} m), "
          f"kąt padania/odbicia od normalnej ≈ {inc:.1f}°, profil: {RIS_PROFILE}")

    print("3) Mapa pokrycia Z RIS…")
    rm_on = compute_radio_map(scene, use_ris=True)
    paths_on = compute_paths(scene, use_ris=True)
    g_on, n_on = path_gain_db_from_paths(paths_on)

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
    print(f"  bez RIS: path gain = {g_off:7.1f} dB  ({n_off} ścieżek)")
    print(f"  z RIS:   path gain = {g_on:7.1f} dB  ({n_on} ścieżek)")
    print(f"  zysk z RIS:          {g_on - g_off:+7.1f} dB")
    print("Strefa cienia (boczna ulica):")
    print(f"  bez RIS: mediana PG = {m_off:7.1f} dB, komórki z sygnałem: {cov_off:5.1f} %")
    print(f"  z RIS:   mediana PG = {m_on:7.1f} dB, komórki z sygnałem: {cov_on:5.1f} %")
    print("========================================\n")

    # --- Wykresy 2D ---
    vmin, vmax = -160, -60
    fig, axs = plt.subplots(1, 3, figsize=(20, 5.5), constrained_layout=True)
    for ax, db, title in [(axs[0], db_off, "Path gain – BEZ RIS"),
                          (axs[1], db_on, "Path gain – Z RIS")]:
        im = ax.imshow(db, origin="lower", extent=ext, cmap="viridis", vmin=vmin, vmax=vmax)
        draw_layout(ax)
        ax.set_title(f"{title} @ {FREQ_HZ/1e9:.2f} GHz")
        fig.colorbar(im, ax=ax, label="dB")
    diff = np.where(np.isfinite(db_on), db_on, vmin) - np.where(np.isfinite(db_off), db_off, vmin)
    im = axs[2].imshow(diff, origin="lower", extent=ext, cmap="RdBu_r", vmin=-30, vmax=30)
    draw_layout(axs[2])
    axs[2].set_title("Zysk RIS [dB] (z RIS − bez RIS)")
    fig.colorbar(im, ax=axs[2], label="dB")
    for ax in axs:
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_aspect("equal")
    axs[0].legend(loc="upper left", fontsize=8)
    fig.savefig(OUT_DIR / "radio_maps.png", dpi=150)
    print(f"Zapisano {OUT_DIR / 'radio_maps.png'}")

    # --- Render 3D (opcjonalny, wolniejszy na CPU) ---
    try:
        cam = Camera(position=[-60.0, -110.0, 120.0], look_at=[30.0, -10.0, 0.0])
        scene.render_to_file(camera=cam, filename=str(OUT_DIR / "render_ris.png"),
                             paths=paths_on, radio_map=rm_on,
                             rm_vmin=vmin, rm_vmax=vmax, resolution=(1280, 800))
        print(f"Zapisano {OUT_DIR / 'render_ris.png'}")
    except Exception as e:  # render nie jest krytyczny
        print(f"[info] render 3D pominięty: {e}")


if __name__ == "__main__":
    main()
