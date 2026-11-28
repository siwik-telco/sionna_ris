# Scenariusz 03 – Poznań, aNB celujący w ul. Wrocławską

Ta sama zabudowa z OSM co w scenariuszu 02, ale aNB jest przesunięty na dachu Kupca Poznańskiego
na **przedłużenie osi ul. Wrocławskiej**: punkt (−47, −133) m, wysokość 24 m. Antena 8x8 celuje
wzdłuż ulicy na północ, około 10° na wschód od północy, z pochyleniem 6° w dół. Wiązka oświetla
całą Wrocławską aż do Starego Rynku, a ulice poprzeczne zostają w cieniu. To kandydaci na RIS.

Oprócz mapy zasięgu są tu narzędzia do analizy, jak dokładnie rozchodzi się fala.

## Uruchomienie

Dwuklik na **`uruchom.bat`** wyświetla menu:

```
 1  Mapa zasięgu: moc i RSSI bez RIS            (poznan_scenario.py, ~2 min)
 2  Wiązka anteny aNB: 3D, przekroje, na mapie  (wiazka_anteny.py,  ~20 s)
 3  Ray tracing: ścieżki fal do UE na ulicach   (raytracing.py,     ~2 min)
 4  Punkty odbić fali od ścian, dachów, gruntu  (punkty_odbic.py,   ~2 min)
 5  Widok z ulicy (oczy pieszego) + odbicia     (widok_z_ulicy.py,  ~3 min)
 6  Wszystko po kolei
```

Z terminala: `py -m uv run <skrypt>.py`.

## Skrypty i zależności między nimi

```
poznan_scenario.py      ← ustawienia sceny, aNB, anteny + funkcje (OSM, budynki, mapy)
   ├── wiazka_anteny.py      (import poznan_scenario)
   └── raytracing.py         (import poznan_scenario; funkcja trace() = ray tracing)
          ├── punkty_odbic.py    (import raytracing)
          └── widok_z_ulicy.py   (import raytracing, punkty_odbic)
```

**Ustawienia aNB, anteny, mocy i szumu zmieniasz tylko w `poznan_scenario.py`.** Pozostałe skrypty
biorą je stamtąd.

| Skrypt | Co robi | Własne parametry (na górze pliku) |
|---|---|---|
| `poznan_scenario.py` | mapa pokrycia: moc P_rx i RSSI bez RIS | jak w scenariuszu 02 (`TX_POWER_DBM`, `ANB_LATLON`, …) |
| `wiazka_anteny.py` | charakterystyka anteny aNB: szyk 8x8 λ/2, elementy 3GPP TR 38.901, jednakowe wagi | parametry elementu (`G_ELEM_DBI`, `THETA_3DB`) |
| `raytracing.py` | odbiorniki co 25 m wzdłuż ulic z OSM, ray tracing (do 5 odbić + dyfrakcja), rysuje ścieżki | `MAX_DEPTH`, `NUM_SAMPLES`, `UE_SPACING` |
| `punkty_odbic.py` | punkty odbić od ścian (kółka), dachów (kwadraty), gruntu (trójkąty) i ugięcia na krawędziach – dyfrakcja (romby), rzutowane na render 3D | `FOV_DEG` |
| `widok_z_ulicy.py` | render z oczu pieszego (1,7 m) w wybranych ulicach + punkty odbić + moc w tym miejscu | `VIEWS` (gdzie stoi obserwator i dokąd patrzy), `EYE_H`, `FOV_DEG` |

## Wyniki (każdy skrypt → własny podfolder w `results/`)

| Folder | Pliki | Co pokazują |
|---|---|---|
| `<data>_bez_ris_<moc>dBm/` | `mapa_mocy_bez_ris.png`, `mapa_rssi_bez_ris.png`, `wysokosci_budynkow.png`, `render_*.png`, `mapa_bez_ris.npz` | zasięg aNB (opis w README scenariusza 02) |
| `<data>_wiazka/` | `wiazka_3d.png` | bryła charakterystyki anteny (zakres 30 dB) |
| | `wiazka_przekroje.png` | przekrój poziomy i pionowy [dBi]; zysk maks. 26,1 dBi, szerokość wiązki 12,4° |
| | `wiazka_na_mapie.png` | zysk anteny w kierunku każdego punktu ulicy (kontury −3 i −10 dB), **bez zasłaniania przez budynki** |
| `<data>_raytracing/` | `promienie_moc.png` | wszystkie ścieżki z góry; kolor i grubość = moc; kółka = moc łączna w odbiorniku (białe = brak) |
| | `promienie_odbicia.png` | ścieżki wg rodzaju: LoS / 1 / 2 / 3+ odbić / dyfrakcja |
| | `render_promienie_*.png` | render 3D ze ścieżkami (z góry, zza aNB, z ukosa) |
| | `odbiorniki.csv` | dla każdego UE: x, y, P_rx, RSSI, liczba ścieżek, typ najmocniejszej ścieżki (LoS / liczba odbić / D = dyfrakcja) |
| `<data>_punkty_odbic/` | `punkty_odbic_zza_anb.png`, `punkty_odbic_z_ukosa.png` | render 3D z samymi punktami odbić i dyfrakcji (punkty zasłonięte pominięte) |
| | `punkty_odbic_mapa.png` | wszystkie punkty odbić i dyfrakcji z góry |
| `<data>_widok_z_ulicy/` | `widok_<ulica>.png` | widok z oczu pieszego w stronę Wrocławskiej, z punktami odbić, P_rx i RSSI w tym miejscu |
| | `widoki_na_mapie.png` | gdzie stoją obserwatorzy i ich stożki widzenia |

## Jak dodać własny widok z ulicy

W `widok_z_ulicy.py` dopisz pozycję do słownika `VIEWS`:

```python
VIEWS = {
    "Kozia":     ((-59.0, 90.3), (-13.9, 78.8)),   # (skąd patrzę), (w który punkt) – metry
    "MojaUlica": ((x_start, y_start), (x_cel, y_cel)),
}
```

Współrzędne odczytasz z osi dowolnej mapy w `results/` (x = wschód, y = północ, w metrach). Obserwator
jest automatycznie przesuwany na środek ulicy.
