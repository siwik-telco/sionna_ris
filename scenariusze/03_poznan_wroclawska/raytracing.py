# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "sionna==0.19.2",
#     "matplotlib",
#     "mapbox-earcut",
# ]
# ///
"""
Ray tracing: konkretne ścieżki fal od aNB do odbiorników rozstawionych wzdłuż ulic (z OSM).
Ta sama scena, aNB i antena co w poznan_scenario.py.

Zapisuje do results/<data>_raytracing/:
  promienie_moc.png        – wszystkie ścieżki z góry, kolor = moc ścieżki [dBm]
  promienie_odbicia.png    – ścieżki wg rodzaju: LoS / 1 / 2 / 3+ odbić / dyfrakcja
  render_promienie_*.png   – render 3D sceny ze ścieżkami
  odbiorniki.csv           – moc i liczba ścieżek w każdym punkcie

JAK URUCHOMIĆ
  dwuklik na uruchom.bat i wybór z menu   (albo w terminalu w tym folderze:
  py -m uv run raytracing.py)
Ustawienia aNB, anteny i sceny bierze z poznan_scenario.py (ten sam folder).
Czas: ok. 1-2 min.

Funkcja trace() jest używana też przez punkty_odbic.py i widok_z_ulicy.py.
"""

from datetime import datetime

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm

import poznan_scenario as S
from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, Camera

MAX_DEPTH = 5                 # maks. liczba odbić
NUM_SAMPLES = 2 * 10**6       # promienie wystrzeliwane z aNB (metoda fibonacci)
UE_SPACING = 25.0             # odstęp odbiorników wzdłuż ulic [m]
MIN_PATH_DBM = S.NOISE_DBM    # nie rysuj ścieżek słabszych niż szum


def street_points(osm, buildings, spacing):
    """Punkty co `spacing` m wzdłuż nazwanych ulic/ciągów pieszych, poza budynkami."""
    pts = []
    for refs, tags in osm.ways.values():
        if "highway" not in tags or not tags.get("name") or tags["highway"] == "platform":
            continue
        p = osm.way_xy(refs)
        if len(p) < 2:
            continue
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        for d in np.arange(spacing / 2, s[-1], spacing):
            i = np.searchsorted(s, d) - 1
            pts.append(p[i] + (d - s[i]) / seg[i] * (p[i + 1] - p[i]))
    pts = np.array(pts)
    x0, x1, y0, y1 = osm.extent()
    pts = pts[(pts[:, 0] > x0 + 2) & (pts[:, 0] < x1 - 2) & (pts[:, 1] > y0 + 2) & (pts[:, 1] < y1 - 2)]
    pts = pts[~S.inside_buildings(buildings, pts)]
    keep = []                                                      # usuń punkty bliżej niż spacing/2
    for p in pts:
        if all(np.linalg.norm(p - q) > spacing / 2 for q in keep):
            keep.append(p)
    return np.array(keep)


def trace():
    """Buduje scenę, stawia aNB i odbiorniki na ulicach, liczy ścieżki. Zwraca dict z wynikami."""
    osm = S.OsmMap(S.HERE / S.OSM_FILE)
    buildings = S.load_buildings(osm)
    scene = load_scene(str(S.build_scene_files(osm, buildings)))
    scene.frequency = S.FREQ_HZ
    anb_xy = osm.xy(*S.ANB_LATLON)
    under = S.building_at(buildings, anb_xy)
    anb_z = S.ANB_HEIGHT if S.ANB_HEIGHT is not None else (under["h"] if under else 0) + S.ANB_MAST
    look = osm.xy(*S.ANB_LOOK_AT_LATLON)
    scene.tx_array = PlanarArray(S.TX_ROWS, S.TX_COLS, 0.5, 0.5, "tr38901", "V")
    scene.rx_array = PlanarArray(1, 1, 0.5, 0.5, "iso", "V")
    scene.synthetic_array = True
    tx_pos = np.array([anb_xy[0], anb_xy[1], anb_z])
    scene.add(Transmitter("aNB", position=tx_pos.tolist(), look_at=[float(look[0]), float(look[1]), S.UE_H],
                          power_dbm=S.TX_POWER_DBM))

    ues = street_points(osm, buildings, UE_SPACING)
    for i, p in enumerate(ues):
        scene.add(Receiver(f"ue{i}", position=[float(p[0]), float(p[1]), S.UE_H]))
    print(f"aNB ({tx_pos[0]:.1f}, {tx_pos[1]:.1f}, {tx_pos[2]:.1f}) m, odbiorników: {len(ues)}")

    print("Ray tracing (compute_paths)…")
    paths = scene.compute_paths(max_depth=MAX_DEPTH, num_samples=NUM_SAMPLES, los=True, reflection=True,
                                diffraction=S.DIFFRACTION, scattering=False)

    # moc każdej ścieżki: wiązka jak w mapie pokrycia (jednakowe wagi na 64 elementach)
    a = np.asarray(paths.a.numpy())[0, :, 0, 0, :, :, 0]          # [rx, tx_ant, path]
    n_ant = a.shape[1]
    p_path = 10 * np.log10(np.maximum(np.abs(a.sum(1) / np.sqrt(n_ant)) ** 2, 1e-30)) + S.TX_POWER_DBM
    mask = np.asarray(paths.mask.numpy())
    mask = mask[0, :, 0, :] if mask.ndim == 4 else mask[0, :, 0, 0, 0, :]
    verts = np.asarray(paths.vertices.numpy())[:, :, 0, :, :]     # [depth, rx, path, 3]
    objs = np.asarray(paths.objects.numpy())[:, :, 0, :]          # [depth, rx, path]
    # typ ścieżki (Sionna: 0 LoS, 1 odbicie, 2 dyfrakcja) – wspólny dla wszystkich odbiorników
    types = np.asarray(paths.types.numpy())[0]                     # [path]
    is_diff = np.broadcast_to(types == paths.DIFFRACTED, mask.shape)   # [rx, path]
    # liczba odbić; ścieżka dyfrakcyjna ma 1 punkt interakcji (krawędź), ale to nie odbicie -> 0
    n_refl = np.where(is_diff, 0, (objs >= 0).sum(0))             # [rx, path]
    valid = mask & (p_path > MIN_PATH_DBM)

    # suma mocy w odbiorniku (koherentnie)
    h = (a.sum(1) / np.sqrt(n_ant) * mask).sum(-1)
    with np.errstate(divide="ignore"):
        p_rx = 10 * np.log10(np.abs(h) ** 2) + S.TX_POWER_DBM

    return dict(osm=osm, buildings=buildings, scene=scene, paths=paths, anb_xy=anb_xy, tx_pos=tx_pos,
                look=look, ues=ues, p_path=p_path, valid=valid, verts=verts, objs=objs, n_refl=n_refl,
                is_diff=is_diff, p_rx=p_rx)


def main():
    """Ray tracing do odbiorników na ulicach + wykresy ścieżek (moc, liczba odbić) + render 3D."""
    out = S.RESULTS_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S}_raytracing"
    out.mkdir(parents=True, exist_ok=True)
    print(f"Wyniki -> {out}")
    T = trace()
    osm, buildings, scene, paths = T["osm"], T["buildings"], T["scene"], T["paths"]
    anb_xy, tx_pos, look, ues = T["anb_xy"], T["tx_pos"], T["look"], T["ues"]
    p_path, valid, verts, objs, n_refl, is_diff, p_rx = (
        T[k] for k in ("p_path", "valid", "verts", "objs", "n_refl", "is_diff", "p_rx"))

    # ścieżki jako łamane (aNB -> punkty odbić / krawędź dyfrakcji -> UE), widok z góry
    segs, pw, nr, df = [], [], [], []
    for r in range(len(ues)):
        for k in np.flatnonzero(valid[r]):
            pts = [tx_pos] + [verts[d, r, k] for d in range(MAX_DEPTH) if objs[d, r, k] >= 0] + \
                  [np.array([ues[r][0], ues[r][1], S.UE_H])]
            segs.append(np.array(pts)[:, :2]); pw.append(p_path[r, k])
            nr.append(n_refl[r, k]); df.append(is_diff[r, k])
    pw, nr, df = np.array(pw), np.array(nr), np.array(df, bool)
    print(f"ścieżek powyżej szumu: {len(segs)}  (LoS: {((nr == 0) & ~df).sum()}, 1 odbicie: {(nr == 1).sum()}, "
          f"2: {(nr == 2).sum()}, 3+: {(nr >= 3).sum()}, dyfrakcja: {df.sum()})")

    # tabela odbiorników; typ najmocniejszej ścieżki: LoS / liczba odbić / D (dyfrakcja)
    with open(out / "odbiorniki.csv", "w", encoding="utf-8") as fh:
        fh.write("ue;x_m;y_m;P_rx_dBm;RSSI_dBm;liczba_sciezek;najmocniejsza_sciezka\n")
        for r, p in enumerate(ues):
            k = np.flatnonzero(valid[r])
            if len(k):
                kb = k[np.argmax(p_path[r, k])]
                best = "D" if is_diff[r, kb] else ("LoS" if n_refl[r, kb] == 0 else str(n_refl[r, kb]))
            else:
                best = "-"
            rssi = S.rssi_dbm(p_rx[r])
            fh.write(f"ue{r};{p[0]:.1f};{p[1]:.1f};{p_rx[r]:.1f};{rssi:.1f};{len(k)};{best}\n")
    print(f"Zapisano {out / 'odbiorniki.csv'}")

    x0, x1, y0, y1 = osm.extent()
    STEP = 5.0
    lo = np.floor(max(MIN_PATH_DBM, np.percentile(pw, 2)) / STEP) * STEP
    hi = np.ceil(pw.max() / STEP) * STEP
    levels = np.arange(lo, hi + STEP, STEP)
    cmap = plt.get_cmap("turbo", len(levels) - 1)
    norm = BoundaryNorm(levels, cmap.N)
    order = np.argsort(pw)                                         # najmocniejsze na wierzchu

    def base(ax):
        """Wspólne tło wykresów: budynki, ulice, aNB, zakres mapy."""
        S.draw_map(ax, osm, buildings, anb_xy)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
        ax.set_facecolor("0.93")

    def rx_markers(ax):
        """Kółka odbiorników pokolorowane mocą łączną (białe = brak ścieżki)."""
        sc = ax.scatter(ues[:, 0], ues[:, 1], c=np.where(np.isfinite(p_rx), p_rx, np.nan), cmap=cmap,
                        norm=norm, s=45, edgecolors="k", zorder=9, plotnonfinite=True)
        sc.cmap.set_bad("w")
        return sc

    # --- wszystkie ścieżki, kolor = moc ---
    fig, ax = plt.subplots(figsize=(11, 12.5), constrained_layout=True)
    base(ax)
    lc = LineCollection([segs[i] for i in order], cmap=cmap, norm=norm, zorder=5,
                        linewidths=0.4 + 2.0 * (pw[order] - lo) / (hi - lo), alpha=0.8)
    lc.set_array(pw[order])
    ax.add_collection(lc)
    rx_markers(ax)
    ax.set_title(f"Ray tracing: {len(segs)} ścieżek aNB -> {len(ues)} odbiorników "
                 f"(maks. {MAX_DEPTH} odbić{' + dyfrakcja' if S.DIFFRACTION else ''}, "
                 f"P_tx = {S.TX_POWER_DBM:.0f} dBm)\n"
                 "kolor linii = moc ścieżki, kółka = moc łączna w odbiorniku (białe = brak ścieżki)")
    cb = fig.colorbar(lc, ax=ax, orientation="horizontal", ticks=levels, fraction=0.04, pad=0.03)
    cb.set_label("moc [dBm]")
    fig.savefig(out / "promienie_moc.png", dpi=140)
    plt.close(fig)
    print(f"Zapisano {out / 'promienie_moc.png'}")

    # --- wg rodzaju ścieżki: LoS / 1 / 2 / 3+ odbić / dyfrakcja ---
    groups = [("LoS (bez odbić)", (nr == 0) & ~df), ("1 odbicie", nr == 1), ("2 odbicia", nr == 2),
              ("3+ odbić", nr >= 3), ("Dyfrakcja (ugięcie na krawędzi budynku)", df)]
    fig, axs = plt.subplots(2, 3, figsize=(23, 17), constrained_layout=True)
    axs.flat[-1].set_visible(False)                                # 5 grup na siatce 2x3
    for ax, (t, sel) in zip(axs.flat, groups):
        base(ax)
        idx = [i for i in order if sel[i]]
        if idx:
            lc = LineCollection([segs[i] for i in idx], cmap=cmap, norm=norm, zorder=5,
                                linewidths=0.6 + 2.0 * (pw[idx] - lo) / (hi - lo), alpha=0.85)
            lc.set_array(pw[idx])
            ax.add_collection(lc)
        ax.scatter(ues[:, 0], ues[:, 1], c="w", s=18, edgecolors="k", zorder=9)
        ax.set_title(f"{t}: {len(idx)} ścieżek")
    fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=axs, orientation="horizontal", ticks=levels,
                 fraction=0.025, pad=0.02, label="moc ścieżki [dBm]")
    fig.savefig(out / "promienie_odbicia.png", dpi=120)
    plt.close(fig)
    print(f"Zapisano {out / 'promienie_odbicia.png'}")

    # --- render 3D ---
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    views = {"z_gory": ([cx, cy, 450.0], [cx, cy + 0.1, 0.0]),
             "zza_anb": ([tx_pos[0] - 15, tx_pos[1] - 70, 70.0], [look[0], look[1], 0.0]),
             "z_ukosa": ([x1 + 40, y0 - 60, 160.0], [cx, cy, 0.0])}
    for name, (pos, la) in views.items():
        scene.add(Camera(f"cam_{name}", position=pos, look_at=la))
        fn = out / f"render_promienie_{name}.png"
        scene.render_to_file(camera=f"cam_{name}", filename=str(fn), paths=paths, show_devices=True,
                             num_samples=S.RENDER_SAMPLES, resolution=S.RENDER_RES)
        print(f"Zapisano {fn}")


if __name__ == "__main__":
    main()
