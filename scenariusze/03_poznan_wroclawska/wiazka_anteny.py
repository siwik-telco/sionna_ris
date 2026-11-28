# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "sionna==0.19.2",
#     "matplotlib",
#     "mapbox-earcut",
# ]
# ///
"""
Charakterystyka promieniowania anteny aNB z poznan_scenario.py (ta sama pozycja, kierunek i antena):
szyk TX_ROWS x TX_COLS, elementy co lambda/2, wzorzec elementu 3GPP TR 38.901 (8 dBi, 65°),
jednakowe wagi = wiązka w osi anteny (tak liczy mapa pokrycia Sionny bez precodingu).

Zapisuje do results/<data>_wiazka/:
  wiazka_3d.png         – bryła charakterystyki 3D
  wiazka_przekroje.png  – przekrój poziomy i pionowy (biegunowo)
  wiazka_na_mapie.png   – zysk anteny w kierunku każdego punktu ulicy (bez zasłaniania przez budynki)

JAK URUCHOMIĆ
  dwuklik na uruchom.bat i wybór z menu   (albo w terminalu w tym folderze:
  py -m uv run wiazka_anteny.py)
Ustawienia aNB, anteny i sceny bierze z poznan_scenario.py (ten sam folder).
Czas: kilkanaście sekund (bez ray tracingu).
"""

from datetime import datetime

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm

import poznan_scenario as S

G_ELEM_DBI = 8.0          # zysk elementu TR 38.901
THETA_3DB = PHI_3DB = 65.0
SLA_V = A_MAX = 30.0


def element_gain_dbi(theta_deg, phi_deg):
    """Wzorzec elementu 3GPP TR 38.901 (theta = kąt od zenitu, 90° = horyzont; phi = azymut)."""
    a_v = -np.minimum(12 * ((theta_deg - 90.0) / THETA_3DB) ** 2, SLA_V)
    a_h = -np.minimum(12 * (phi_deg / PHI_3DB) ** 2, A_MAX)
    return -np.minimum(-(a_v + a_h), A_MAX) + G_ELEM_DBI


def array_gain_dbi(d_local, rows=S.TX_ROWS, cols=S.TX_COLS):
    """Zysk szyku [dBi] w kierunkach d_local [...,3] (układ anteny: x = oś wiązki, y = lewo, z = góra)."""
    d = d_local / np.linalg.norm(d_local, axis=-1, keepdims=True)
    theta = np.degrees(np.arccos(np.clip(d[..., 2], -1, 1)))
    phi = np.degrees(np.arctan2(d[..., 1], d[..., 0]))
    yy = (np.arange(cols) - (cols - 1) / 2) * 0.5                  # w długościach fali
    zz = (np.arange(rows) - (rows - 1) / 2) * 0.5
    af_y = np.exp(2j * np.pi * d[..., 1, None] * yy).sum(-1)
    af_z = np.exp(2j * np.pi * d[..., 2, None] * zz).sum(-1)
    af_db = 10 * np.log10(np.maximum(np.abs(af_y * af_z) ** 2 / (rows * cols), 1e-12))
    g = element_gain_dbi(theta, phi) + af_db
    return np.where(np.abs(phi) <= 90, g, g)                        # (tył – wzorzec elementu tłumi -30 dB)


def antenna_frame(pos, look_at):
    """Układ współrzędnych anteny jako macierz 3x3 (kolumny: oś wiązki, lewo, góra) –
    tak samo, jak Sionna ustawia nadajnik z parametrem look_at (bez obrotu wokół osi)."""
    x = look_at - pos
    x = x / np.linalg.norm(x)
    y = np.cross([0, 0, 1.0], x)
    y = y / np.linalg.norm(y)
    z = np.cross(x, y)
    return np.column_stack([x, y, z])                              # kolumny = osie anteny w świecie


def hpbw(angles, gains):
    """Szerokość wiązki -3 dB [°] z przekroju charakterystyki."""
    pk = gains.max()
    above = angles[gains >= pk - 3]
    return above.max() - above.min()


def main():
    """Liczy charakterystykę anteny aNB i zapisuje przekroje, bryłę 3D i odcisk wiązki na mapie."""
    out = S.RESULTS_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S}_wiazka"
    out.mkdir(parents=True, exist_ok=True)

    osm = S.OsmMap(S.HERE / S.OSM_FILE)
    buildings = S.load_buildings(osm)
    anb_xy = osm.xy(*S.ANB_LATLON)
    under = S.building_at(buildings, anb_xy)
    anb_z = S.ANB_HEIGHT if S.ANB_HEIGHT is not None else (under["h"] if under else 0) + S.ANB_MAST
    pos = np.array([*anb_xy, anb_z])
    la = osm.xy(*S.ANB_LOOK_AT_LATLON)
    look = np.array([*la, S.UE_H])
    R = antenna_frame(pos, look)
    az_bs = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    tilt = -np.degrees(np.arcsin(R[2, 0]))
    peak = array_gain_dbi(np.array([1.0, 0, 0]))
    print(f"aNB: ({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}) m, oś wiązki: azymut {az_bs:.1f}° od wschodu "
          f"({90 - az_bs:.1f}° od północy), pochylenie w dół {tilt:.1f}°")

    # --- przekroje ---
    a = np.linspace(-180, 180, 3601)
    ar = np.radians(a)
    g_h = array_gain_dbi(np.stack([np.cos(ar), np.sin(ar), 0 * ar], -1))      # poziomy
    g_v = array_gain_dbi(np.stack([np.cos(ar), 0 * ar, np.sin(ar)], -1))      # pionowy
    bw_h, bw_v = hpbw(a, g_h), hpbw(a, g_v)
    print(f"zysk maksymalny: {peak:.1f} dBi, szerokość wiązki -3 dB: poziomo {bw_h:.1f}°, pionowo {bw_v:.1f}°")
    fig, axs = plt.subplots(1, 2, subplot_kw=dict(projection="polar"), figsize=(13, 6.5),
                            constrained_layout=True)
    for ax, g, t, bw in [(axs[0], g_h, "Przekrój poziomy (azymut)", bw_h),
                         (axs[1], g_v, "Przekrój pionowy (elewacja)", bw_v)]:
        ax.plot(ar, np.maximum(g, peak - 40), lw=1.5)
        ax.set_rlim(peak - 40, peak + 2)
        ax.set_theta_zero_location("N" if ax is axs[0] else "E")
        ax.set_theta_direction(1 if ax is axs[0] else 1)
        ax.set_title(f"{t}\nmax {peak:.1f} dBi, HPBW {bw:.1f}°", pad=18)
        ax.set_rlabel_position(135)
    axs[0].text(0, peak + 6, "oś wiązki\n(wzdłuż Wrocławskiej)", ha="center", fontsize=9)
    fig.suptitle(f"Antena aNB: szyk {S.TX_ROWS}x{S.TX_COLS}, elementy 3GPP TR 38.901, "
                 f"{S.FREQ_HZ/1e9:.2f} GHz – zysk [dBi]")
    fig.savefig(out / "wiazka_przekroje.png", dpi=140)
    plt.close(fig)
    print(f"Zapisano {out / 'wiazka_przekroje.png'}")

    # --- bryła 3D ---
    th, ph = np.meshgrid(np.radians(np.linspace(0, 180, 361)), np.radians(np.linspace(-180, 180, 721)))
    d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
    g = array_gain_dbi(d)
    r = np.clip(g - (peak - 30), 0, None)                          # zakres 30 dB
    X, Y, Z = r * d[..., 0], r * d[..., 1], r * d[..., 2]
    fig = plt.figure(figsize=(10, 8), constrained_layout=True)
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(X, Y, Z, facecolors=plt.cm.turbo(np.clip(r / 30, 0, 1)), rstride=2, cstride=2,
                    linewidth=0, antialiased=True, shade=False)
    m = r.max()
    ax.set_xlim(0, m); ax.set_ylim(-m / 2, m / 2); ax.set_zlim(-m / 2, m / 2)
    ax.set_box_aspect((2, 2, 2))
    ax.set_xlabel("x – oś wiązki"); ax.set_ylabel("y – poziomo"); ax.set_zlabel("z – pionowo")
    ax.view_init(elev=20, azim=-60)
    fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(peak - 30, peak), plt.cm.turbo), ax=ax,
                 shrink=0.6, label="zysk [dBi]")
    ax.set_title(f"Charakterystyka 3D anteny aNB (zakres 30 dB, max {peak:.1f} dBi)")
    fig.savefig(out / "wiazka_3d.png", dpi=140)
    plt.close(fig)
    print(f"Zapisano {out / 'wiazka_3d.png'}")

    # --- wiązka na mapie ---
    x0, x1, y0, y1 = osm.extent()
    xs, ys = np.arange(x0, x1, 1.0), np.arange(y0, y1, 1.0)
    P = np.stack(np.meshgrid(xs, ys) + [np.full((len(ys), len(xs)), S.UE_H)], -1)
    dl = (P - pos) @ R                                             # do układu anteny
    gmap = array_gain_dbi(dl)
    inside = S.inside_buildings(buildings, P[..., :2])
    gmap = np.where(inside, np.nan, gmap)
    levels = np.arange(np.floor(peak) - 30, np.ceil(peak) + 1, 3.0)
    cmap = plt.get_cmap("turbo", len(levels) - 1).copy()
    cmap.set_bad("0.85"); cmap.set_under("#1b0c41")
    fig, ax = plt.subplots(figsize=(11, 12), constrained_layout=True)
    im = ax.imshow(gmap, origin="lower", extent=[xs[0], xs[-1] + 1, ys[0], ys[-1] + 1], cmap=cmap,
                   norm=BoundaryNorm(levels, cmap.N), interpolation="nearest")
    cs = ax.contour(xs + 0.5, ys + 0.5, np.where(inside, -99, array_gain_dbi(dl)),
                    levels=[peak - 10, peak - 3], colors=["w", "k"], linewidths=[1, 1.6])
    ax.clabel(cs, fmt={peak - 10: "-10 dB", peak - 3: "-3 dB"}, fontsize=8)
    S.draw_map(ax, osm, buildings, anb_xy)
    L = 260
    ax.annotate("", xy=pos[:2] + L * R[:2, 0] / np.linalg.norm(R[:2, 0]), xytext=pos[:2],
                arrowprops=dict(arrowstyle="->", color="r", lw=1.5, ls="--"), zorder=8)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
    ax.set_xlabel("x [m] (wschód)"); ax.set_ylabel("y [m] (północ)")
    ax.set_title(f"Wiązka aNB na wysokości UE ({S.UE_H} m): zysk anteny w kierunku punktu [dBi]\n"
                 f"oś: {90 - az_bs:.1f}° od północy, pochylenie {tilt:.1f}° w dół, "
                 f"HPBW {bw_h:.1f}° x {bw_v:.1f}°  (bez zasłaniania przez budynki)")
    ax.legend(loc="upper left")
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", ticks=levels, extend="min", fraction=0.04,
                      pad=0.03)
    cb.set_label("zysk anteny [dBi]  (kontury: -3 dB i -10 dB od maksimum)")
    fig.savefig(out / "wiazka_na_mapie.png", dpi=140)
    plt.close(fig)
    print(f"Zapisano {out / 'wiazka_na_mapie.png'}")


if __name__ == "__main__":
    main()
