# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "sionna==0.19.2",
#     "matplotlib",
#     "mapbox-earcut",
# ]
# ///
"""
Widok z perspektywy pieszego (oczy na 1.7 m) stojącego w ulicy poprzecznej i patrzącego
w stronę ul. Wrocławskiej. Na render nałożone są punkty odbić fali od aNB (jak w punkty_odbic.py)
i podane RSSI w miejscu, w którym stoi obserwator.

Zapisuje do results/<data>_widok_z_ulicy/:
  widok_<ulica>.png    – widok z ulicy z punktami odbić
  widoki_na_mapie.png  – gdzie stoi obserwator i w którą stronę patrzy

JAK URUCHOMIĆ
  dwuklik na uruchom.bat i wybór z menu   (albo w terminalu w tym folderze:
  py -m uv run widok_z_ulicy.py)
Ustawienia aNB, anteny i sceny bierze z poznan_scenario.py (ten sam folder).
Czas: ok. 2-3 min.

Własne miejsca obserwatora: słownik VIEWS (punkt startu i punkt, w który patrzy, w metrach;
współrzędne odczytasz z osi dowolnej mapy z results/).
"""

from datetime import datetime

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D

import poznan_scenario as S
import raytracing as RT
import punkty_odbic as PO
from sionna.rt import Camera, Receiver

EYE_H = 1.7                    # wysokość oczu [m]
LOOK_H = 6.0                   # wysokość punktu, na który patrzymy (lekko w górę, na fasady)
FOV_DEG = 75.0                 # kąt widzenia (poziomo)
RES = (1600, 1000)

# obserwator: (start, cel) w metrach – zaznaczone strzałki na mapie
VIEWS = {
    "Kozia":     ((-59.0, 90.3), (-13.9, 78.8)),
    "Golebia":   ((-65.1, 23.6), (-36.7, 16.4)),
    "Jaskolcza": ((-68.1, -35.2), (-51.2, -42.4)),
}


def snap_to_street(buildings, p, d):
    """Przesuwa punkt na środek wolnego przejścia w poprzek kierunku d (żeby stać na środku ulicy)."""
    n = np.array([-d[1], d[0]])
    s = np.arange(-15, 15.01, 0.25)
    free = ~S.inside_buildings(buildings, p + s[:, None] * n)
    if not free.any():
        return p
    runs, cur = [], []
    for si, f in zip(s, free):
        if f:
            cur.append(si)
        elif cur:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    run = min(runs, key=lambda r: 0 if r[0] <= 0 <= r[-1] else min(abs(r[0]), abs(r[-1])))
    return p + (run[0] + run[-1]) / 2 * n


def main():
    """Dla każdego widoku z VIEWS: obserwator na środku ulicy, moc w tym miejscu, render z oczu
    pieszego z nałożonymi punktami odbić; na końcu mapa z pozycjami obserwatorów."""
    out = S.RESULTS_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S}_widok_z_ulicy"
    out.mkdir(parents=True, exist_ok=True)
    print(f"Wyniki -> {out}")
    T = RT.trace()
    scene, osm, buildings, paths = T["scene"], T["osm"], T["buildings"], T["paths"]
    valid, verts, objs, p_path = T["valid"], T["verts"], T["objs"], T["p_path"]

    pts, pw = [], []
    for r, k in zip(*np.nonzero(valid)):
        for dd in range(verts.shape[0]):
            if objs[dd, r, k] >= 0:
                pts.append(verts[dd, r, k]); pw.append(p_path[r, k])
    pts, pw = np.array(pts), np.array(pw)
    ground = pts[:, 2] < PO.GROUND_Z
    roof = np.array([not g and (b := S.building_at(buildings, p[:2])) is not None and abs(p[2] - b["h"]) < 0.3
                     for p, g in zip(pts, ground)])
    kinds = (("o", ~ground & ~roof), ("s", roof), ("^", ground))

    STEP = 5.0
    lo = np.floor(np.percentile(pw, 2) / STEP) * STEP
    hi = np.ceil(pw.max() / STEP) * STEP
    levels = np.arange(lo, hi + STEP, STEP)
    cmap = plt.get_cmap("turbo", len(levels) - 1)
    norm = BoundaryNorm(levels, cmap.N)
    srt = np.argsort(pw)

    # pozycje obserwatorów + RSSI w tych miejscach (ray tracing do odbiornika "na oczach")
    eyes = {}
    for name, (a, b) in VIEWS.items():
        a, b = np.array(a), np.array(b)
        d = (b - a) / np.linalg.norm(b - a)
        eye = snap_to_street(buildings, a, d)
        tgt = snap_to_street(buildings, b, d)
        eyes[name] = (eye, tgt)
    for r in list(scene.receivers):
        scene.remove(r)
    for name, (eye, _) in eyes.items():
        scene.add(Receiver(f"oko_{name}", position=[float(eye[0]), float(eye[1]), S.UE_H]))
    pe = scene.compute_paths(max_depth=RT.MAX_DEPTH, num_samples=RT.NUM_SAMPLES, los=True, reflection=True,
                             diffraction=False, scattering=False)
    a = np.asarray(pe.a.numpy())[0, :, 0, 0, :, :, 0]
    h = (a.sum(1) / np.sqrt(a.shape[1])).sum(-1)
    with np.errstate(divide="ignore"):
        p_eye = 10 * np.log10(np.abs(h) ** 2) + S.TX_POWER_DBM
    n_eye = (np.abs(a.sum(1)) > 0).sum(-1)

    legend = [Line2D([], [], marker="o", ls="", mfc="0.6", mec="k", label="odbicie od ściany"),
              Line2D([], [], marker="s", ls="", mfc="0.6", mec="k", label="odbicie od dachu"),
              Line2D([], [], marker="^", ls="", mfc="0.6", mec="k", label="odbicie od gruntu")]

    for i, (name, (eye, tgt)) in enumerate(eyes.items()):
        d = (tgt - eye) / np.linalg.norm(tgt - eye)
        cpos = [float(eye[0]), float(eye[1]), EYE_H]
        cla = [float(tgt[0] + 30 * d[0]), float(tgt[1] + 30 * d[1]), LOOK_H]
        cam = Camera(f"cam_ulica_{name}", position=cpos, look_at=cla)
        scene.add(cam)
        base_png = out / f"_render_{name}.png"
        scene.render_to_file(camera=cam.name, filename=str(base_png), paths=None, show_devices=False,
                             num_samples=S.RENDER_SAMPLES, resolution=RES, fov=FOV_DEG)
        img = plt.imread(base_png)
        c2w = np.array(cam.world_transform.matrix.numpy())
        u, v, ok = PO.project(c2w, pts, RES, fov_deg=FOV_DEG)
        vis = ok & PO.visible(scene.mi_scene, np.array(cpos), pts)
        dist = np.linalg.norm(pts - np.array(cpos), axis=1)
        size = (20 + 120 * (pw - lo) / (hi - lo)) * np.clip(60 / np.maximum(dist, 5), 0.4, 3)

        fig, ax = plt.subplots(figsize=(RES[0] / 100, RES[1] / 100 + 1.3), constrained_layout=True)
        ax.imshow(img)
        for m, sel in kinds:
            idx = [j for j in srt if vis[j] and sel[j]]
            ax.scatter(u[idx], v[idx], c=pw[idx], cmap=cmap, norm=norm, s=size[idx], marker=m,
                       edgecolors="k", linewidths=0.6, zorder=5)
        ax.set_xlim(0, RES[0]); ax.set_ylim(RES[1], 0); ax.axis("off")
        ax.legend(handles=legend, loc="upper right", fontsize=10, framealpha=0.9)
        rssi = S.rssi_dbm(p_eye[i])
        sig = f"P_rx = {p_eye[i]:.1f} dBm ({n_eye[i]} ścieżek)" if np.isfinite(p_eye[i]) else "brak ścieżki"
        ax.set_title(f"Widok z ul. {name.replace('Golebia', 'Gołębiej').replace('Jaskolcza', 'Jaskółczej')} "
                     f"w stronę Wrocławskiej (oczy {EYE_H} m, kąt widzenia {FOV_DEG:.0f}°)\n"
                     f"w tym miejscu: {sig}, RSSI = {rssi:.1f} dBm  |  widocznych punktów odbić: {vis.sum()}",
                     fontsize=12)
        fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, orientation="horizontal", ticks=levels,
                     fraction=0.04, pad=0.01, label="moc ścieżki, która odbija się w tym punkcie [dBm]")
        fn = out / f"widok_{name}.png"
        fig.savefig(fn, dpi=100)
        plt.close(fig)
        base_png.unlink()
        print(f"{name}: oko ({eye[0]:.1f}, {eye[1]:.1f}), {sig}, RSSI {rssi:.1f} dBm, "
              f"widocznych punktów {vis.sum()} -> {fn.name}")

    # mapa: gdzie stoją obserwatorzy
    fig, ax = plt.subplots(figsize=(11, 12.5), constrained_layout=True)
    S.draw_map(ax, osm, buildings, T["anb_xy"])
    for m, sel in kinds:
        idx = [j for j in srt if sel[j]]
        ax.scatter(pts[idx, 0], pts[idx, 1], c=pw[idx], cmap=cmap, norm=norm, s=18, marker=m,
                   edgecolors="k", linewidths=0.3, zorder=8)
    for name, (eye, tgt) in eyes.items():
        d = (tgt - eye) / np.linalg.norm(tgt - eye)
        ax.plot(*eye, "o", c="m", ms=10, mec="k", zorder=10)
        for sgn in (-1, 1):                                        # stożek widzenia
            ang = np.radians(sgn * FOV_DEG / 2)
            rd = np.array([d[0] * np.cos(ang) - d[1] * np.sin(ang), d[0] * np.sin(ang) + d[1] * np.cos(ang)])
            ax.plot(*np.column_stack([eye, eye + 60 * rd]), c="m", lw=1, ls="--", zorder=9)
        ax.text(eye[0], eye[1] - 7, name, color="m", fontsize=9, fontweight="bold", ha="center", zorder=11)
    x0, x1, y0, y1 = osm.extent()
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.set_facecolor("0.93")
    ax.set_title("Gdzie stoi obserwator (fioletowe kropki) i co widzi (stożek widzenia)")
    fig.savefig(out / "widoki_na_mapie.png", dpi=120)
    plt.close(fig)
    print(f"Zapisano {out / 'widoki_na_mapie.png'}")


if __name__ == "__main__":
    main()
