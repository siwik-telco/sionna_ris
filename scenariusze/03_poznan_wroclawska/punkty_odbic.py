# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "sionna==0.19.2",
#     "matplotlib",
#     "mapbox-earcut",
# ]
# ///
"""
Punkty odbić i dyfrakcji: te same ścieżki co w raytracing.py, ale zamiast linii – tylko miejsca, w których
fala odbija się od ściany (kółka), dachu (kwadraty), gruntu (trójkąty) albo ugina się na krawędzi
budynku – dyfrakcja (romby). Kolor = moc ścieżki [dBm].

Render 3D bez ścieżek + punkty rzutowane tą samą kamerą (perspektywa Mitsuba, fov 45° poziomo).
Punkty zasłonięte przez budynki (niewidoczne z kamery) są pomijane.

Zapisuje do results/<data>_punkty_odbic/:
  punkty_odbic_<widok>.png  – render 3D z punktami
  punkty_odbic_mapa.png     – to samo z góry (mapa 2D)

JAK URUCHOMIĆ
  dwuklik na uruchom.bat i wybór z menu   (albo w terminalu w tym folderze:
  py -m uv run punkty_odbic.py)
Ustawienia aNB, anteny i sceny bierze z poznan_scenario.py (ten sam folder).
Czas: ok. 2 min (ray tracing + 2 rendery).
"""

from datetime import datetime

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
import mitsuba as mi
import drjit as dr

import poznan_scenario as S
import raytracing as RT
from sionna.rt import Camera

FOV_DEG = 45.0             # domyślne pole widzenia render_to_file w Sionnie (oś pozioma)
GROUND_Z = 0.05            # punkty niżej = odbicie od gruntu


def project(cam_to_world, pts, res, fov_deg=FOV_DEG):
    """Rzut punktów świata na piksele obrazu (Mitsuba: kamera patrzy wzdłuż +z, +x = lewo)."""
    w2c = np.linalg.inv(cam_to_world)
    p = (w2c @ np.column_stack([pts, np.ones(len(pts))]).T).T[:, :3]
    W, H = res
    tx = np.tan(np.radians(fov_deg) / 2)
    ty = tx * H / W
    z = p[:, 2]
    u = (1 - p[:, 0] / (z * tx)) / 2 * W
    v = (1 - p[:, 1] / (z * ty)) / 2 * H
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return u, v, ok


def visible(mi_scene, cam_pos, pts, tol=0.5):
    """True, jeśli punkt nie jest zasłonięty z pozycji kamery (test promienia w scenie Mitsuby)."""
    d = pts - cam_pos
    dist = np.linalg.norm(d, axis=1)
    d = d / dist[:, None]
    ray = mi.Ray3f(mi.Point3f(*[np.full(len(pts), c, dtype=np.float32) for c in cam_pos]),
                   mi.Vector3f(*[d[:, i].astype(np.float32) for i in range(3)]))
    si = mi_scene.ray_intersect(ray)
    t = np.array(si.t)
    return ~(np.isfinite(t) & (t < dist - tol))


# rodzaje punktów interakcji: (marker matplotlib, klucz, opis w legendzie)
KINDS = [("o", "sciana", "odbicie od ściany"),
         ("s", "dach", "odbicie od dachu"),
         ("^", "grunt", "odbicie od gruntu"),
         ("D", "krawedz", "ugięcie na krawędzi (dyfrakcja)")]


def interaction_points(T):
    """Wszystkie punkty interakcji ścieżek z wyniku raytracing.trace().
    Zwraca (punkty [N,3], moc ścieżki [N] w dBm, rodzaj [N] – klucz z KINDS)."""
    valid, verts, objs, p_path, is_diff = T["valid"], T["verts"], T["objs"], T["p_path"], T["is_diff"]
    pts, pw, diff = [], [], []
    for r, k in zip(*np.nonzero(valid)):
        for d in range(verts.shape[0]):
            if objs[d, r, k] >= 0:                                 # -1 = brak interakcji na tej głębokości
                pts.append(verts[d, r, k]); pw.append(p_path[r, k]); diff.append(is_diff[r, k])
    pts, pw, diff = np.array(pts), np.array(pw), np.array(diff, bool)
    cat = np.full(len(pts), "sciana", dtype=object)
    for i, p in enumerate(pts):
        if diff[i]:
            cat[i] = "krawedz"                                     # punkt na krawędzi (narożnik, gzyms)
        elif p[2] < GROUND_Z:
            cat[i] = "grunt"
        else:                                                      # na wysokości dachu budynku -> dach
            b = S.building_at(T["buildings"], p[:2])
            if b is not None and abs(p[2] - b["h"]) < 0.3:
                cat[i] = "dach"
    return pts, pw, cat


def legend_handles():
    """Elementy legendy dla rodzajów punktów (szare – kolor oznacza moc)."""
    return [Line2D([], [], marker=m, ls="", mfc="0.6", mec="k", label=lab) for m, _, lab in KINDS]


def main():
    """Ray tracing (raytracing.trace), zebranie punktów odbić, render + nakładka punktów, mapa z góry."""
    out = S.RESULTS_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S}_punkty_odbic"
    out.mkdir(parents=True, exist_ok=True)
    print(f"Wyniki -> {out}")
    T = RT.trace()
    scene, osm, buildings = T["scene"], T["osm"], T["buildings"]
    pts, pw, cat = interaction_points(T)
    kinds = [(m, cat == key) for m, key, _ in KINDS]
    print("punktów interakcji: " + str(len(pts)) + " (" +
          ", ".join(f"{lab}: {(cat == key).sum()}" for _, key, lab in KINDS) + ")")

    STEP = 5.0
    lo = np.floor(np.percentile(pw, 2) / STEP) * STEP
    hi = np.ceil(pw.max() / STEP) * STEP
    levels = np.arange(lo, hi + STEP, STEP)
    cmap = plt.get_cmap("turbo", len(levels) - 1)
    norm = BoundaryNorm(levels, cmap.N)
    srt = np.argsort(pw)                                           # mocniejsze na wierzchu
    size = 12 + 70 * (pw - lo) / (hi - lo)
    legend = legend_handles() + [
              Line2D([], [], marker="o", ls="", mfc="#2ecc71", mec="k", ms=9, label="odbiornik (UE)"),
              Line2D([], [], marker="o", ls="", mfc="#3498db", mec="k", ms=9, label="aNB")]

    x0, x1, y0, y1 = osm.extent()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    tx_pos, look = T["tx_pos"], T["look"]
    views = {"zza_anb": ([tx_pos[0] - 15, tx_pos[1] - 70, 70.0], [look[0], look[1], 0.0]),
             "z_ukosa": ([x1 + 40, y0 - 60, 160.0], [cx, cy, 0.0])}
    res = S.RENDER_RES
    for name, (cpos, cla) in views.items():
        cam = Camera(f"cam_{name}", position=cpos, look_at=cla)
        scene.add(cam)
        base_png = out / f"_render_{name}.png"
        scene.render_to_file(camera=f"cam_{name}", filename=str(base_png), paths=None, show_devices=True,
                             num_samples=S.RENDER_SAMPLES, resolution=res, fov=FOV_DEG)
        img = plt.imread(base_png)
        c2w = np.array(cam.world_transform.matrix.numpy())
        u, v, ok = project(c2w, pts, res)
        vis = ok & visible(scene.mi_scene, np.array(cpos, float), pts)
        fig, ax = plt.subplots(figsize=(res[0] / 100, res[1] / 100 + 1.2), constrained_layout=True)
        ax.imshow(img)
        for m, sel in kinds:
            idx = [i for i in srt if vis[i] and sel[i]]
            ax.scatter(u[idx], v[idx], c=pw[idx], cmap=cmap, norm=norm, s=size[idx], marker=m,
                       edgecolors="k", linewidths=0.5, zorder=5)
        ax.set_xlim(0, res[0]); ax.set_ylim(res[1], 0); ax.axis("off")
        ax.legend(handles=legend, loc="upper right", fontsize=9, framealpha=0.9)
        ax.set_title(f"Punkty odbić fali od aNB – widok {name.replace('_', ' ')} "
                     f"({vis.sum()} widocznych z {len(pts)}; zasłonięte pominięto)")
        fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, orientation="horizontal", ticks=levels,
                     fraction=0.04, pad=0.01, label="moc ścieżki, która odbija się w tym punkcie [dBm]")
        fn = out / f"punkty_odbic_{name}.png"
        fig.savefig(fn, dpi=100)
        plt.close(fig)
        base_png.unlink()
        print(f"Zapisano {fn}")

    # --- mapa z góry ---
    fig, ax = plt.subplots(figsize=(11, 12.5), constrained_layout=True)
    S.draw_map(ax, osm, buildings, T["anb_xy"])
    for m, sel in kinds:
        idx = [i for i in srt if sel[i]]
        ax.scatter(pts[idx, 0], pts[idx, 1], c=pw[idx], cmap=cmap, norm=norm, s=size[idx] * 0.6,
                   marker=m, edgecolors="k", linewidths=0.4, zorder=8)
    ues = T["ues"]
    ax.scatter(ues[:, 0], ues[:, 1], s=14, c="w", edgecolors="0.4", zorder=7)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.set_facecolor("0.93")
    n = {key: (cat == key).sum() for _, key, _ in KINDS}
    ax.legend(handles=legend_handles(), loc="upper left", fontsize=9, framealpha=0.9)
    ax.set_title(f"Punkty interakcji z góry: {n['sciana']} odbić od ścian, {n['dach']} od dachów, "
                 f"{n['grunt']} od gruntu, {n['krawedz']} ugięć na krawędziach\nbiałe kropki = odbiorniki")
    fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, orientation="horizontal", ticks=levels,
                 fraction=0.04, pad=0.03, label="moc ścieżki [dBm]")
    fig.savefig(out / "punkty_odbic_mapa.png", dpi=140)
    plt.close(fig)
    print(f"Zapisano {out / 'punkty_odbic_mapa.png'}")


if __name__ == "__main__":
    main()
