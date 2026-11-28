# Scenariusz 01 – ulica testowa z RIS

Sztuczne skrzyżowanie: aNB na dachu bloku nadaje wzdłuż ulicy głównej, a boczna ulica jest zasłonięta
budynkiem B, więc leży w strefie cienia. RIS na maszcie w narożniku odbija falę z aNB w boczną ulicę.
Skrypt porównuje zasięg **bez RIS** i **z RIS**.

```
                 y (północ)
                 ^      [ N: h=12 m ]                      [ E: h=15 ]
                 |  +------------------------------------+ RIS
   [ A: h=10.5 ] |  aNB ===== ulica główna ==============> *
                 |  +------------------------------------+
                 |      [ B: h=18 m, zasłania ]  | boczna |  [ C: h=15 ]
                 |                               | ulica  |
                 |                               | CIEŃ   |
                 +----------------------------------------------> x (wschód)
```

## Uruchomienie

Dwuklik na **`uruchom.bat`** albo `py -m uv run ris_scenario.py`. Liczenie trwa około 5 minut na CPU.

## Pliki

| Plik | Co to |
|---|---|
| `ris_scenario.py` | cały scenariusz; parametry na górze pliku w sekcji **PARAMETRY** |
| `uruchom.bat` | uruchomienie dwuklikiem |
| `results/` | wyniki; nowy podfolder `<data>_<profil RIS>_<moc>dBm/` na każde uruchomienie |

## Najważniejsze parametry

| Parametr | Domyślnie | Znaczenie |
|---|---|---|
| `TX_POWER_DBM` | 50 | moc na wyjściu anteny aNB [dBm] |
| `BUILDINGS` | 5 budynków | prostokąty `(x0, x1, y0, y1, wysokość)` w metrach |
| `BTS_POS`, `RIS_POS`, `UE_POS` | – | położenia aNB, RIS i testowego UE [m] |
| `SHADOW_TARGET` | (46, −32, 1,5) | punkt, w który RIS ma kierować falę |
| `RIS_PROFILE` | `"codebook"` | skąd fazy RIS: `"gradient"` / `"focusing"` (idealne, z Sionny), `"angles"` (Twoje kąty w `RIS_DESIGN`), `"file"` (mapa faz z CSV), `"codebook"` |
| `RIS_CODE` | `"auto"` | słowo kodowe: `"auto"` (najlepsze dla celu), kąt z codebooka (np. `30`) albo kod (`"0011001100110011"`) |
| `RIS_NORMAL` | `(-160, 0)` | orientacja płyty: `None` (dwusieczna aNB–cel), `"bts"` (prosto na aNB) albo `(azymut, pochylenie)` w stopniach |
| `RIS_SPACING_WL` | 0,47 | rozstaw elementów RIS w długościach fali |
| `RIS_PHASE_BITS` | `None` | kwantyzacja faz (1 = 1-bit, 2 = 2-bit…) |
| `DIFFRACTION` | `True` | ugięcie fali na krawędziach budynków; `False` = same odbicia, szybciej |
| `RENDER_3D` | `True` | render 3D ze ścieżkami |

## Wyniki (w folderze `results/<data>…/`)

| Plik | Co pokazuje |
|---|---|
| `radio_maps.png` | moc odbierana [dBm] w całej scenie: bez RIS, z RIS i różnica (zielone = nowy zasięg dzięki RIS). Liczona mapą pokrycia: szybko, ale **mały RIS może być tu niewidoczny** |
| `shadow_zone_paths.png` | to samo dla bocznej ulicy, liczone dokładnie solverem ścieżek na siatce co 1 m. **To jest właściwy wynik dla RIS z codebooka**. Przy UE wpisana jest moc |
| `ris_pattern.png` | profil fazy płyty (konwencja jak w CSV: wiersz 0 = góra, kolumna 0 = lewa) + charakterystyka re-radiacji RIS dla fali z aNB, z zaznaczonym celem i kierunkiem odbicia lustrzanego |
| `render_top.png`, `render_south.png` | render 3D sceny ze ścieżkami propagacji |

Skrypt drukuje też w konsoli: tabelę słów kodowych z poziomem w kierunku celu, wybrane słowo, kąty
na aNB i na cel w układzie RIS oraz moc u testowego UE bez i z RIS.

## Codebook

Plik: `dane/codebook/ris_codebook.csv` (separator `;`). Kolumny: kąt docelowy, kod 16 kolumn
(„1” = faza 180°), kąt wiązki przy padaniu prostopadłym, poziom względem płyty, listki boczne.
Charakterystyki z projektu RIS: `dane/codebook/*.png`.
