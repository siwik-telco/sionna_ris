# Sionna RT – symulacje propagacji 7.75 GHz z RIS

Symulacje ray tracingu (NVIDIA Sionna RT) dla aNB (6G) na 7.75 GHz i RIS (Reconfigurable Intelligent
Surface), który doświetla strefy cienia. Są tu trzy scenariusze: sztuczna ulica testowa i dwa
scenariusze w Poznaniu, z budynkami z OpenStreetMap.

---

## Szybki start

1. Wejdź do folderu scenariusza, np. `scenariusze/03_poznan_wroclawska/`.
2. Kliknij dwukrotnie **`uruchom.bat`**.
3. Wyniki (obrazki PNG) pojawią się w podfolderze `results/` tego scenariusza. Każde uruchomienie
   tworzy nowy folder z datą, więc stare wyniki nigdy nie są nadpisywane.

Przy pierwszym uruchomieniu `uruchom.bat` sam instaluje narzędzie **uv**, które pobiera Pythona 3.11
i wszystkie biblioteki (Sionna 0.19.2, TensorFlow, Mitsuba – około 500 MB, kilka minut). Kolejne
uruchomienia startują od razu. Twojego systemowego Pythona to nie dotyka.

### Wymagania

| Co | Po co |
|---|---|
| Windows + Python (dowolna wersja, launcher `py`) | żeby zainstalować `uv` |
| **LLVM** w `C:\Program Files\LLVM` | Sionna liczy na **CPU** przez LLVM (bez karty NVIDIA). Instalator: [github.com/llvm/llvm-project/releases](https://github.com/llvm/llvm-project/releases), plik `LLVM-*-win64.exe` |
| (opcjonalnie) karta NVIDIA | Sionna sama użyje GPU (CUDA), jeśli jest – obliczenia kilkadziesiąt razy szybsze |

Skrypty same ustawiają ścieżkę do LLVM (`DRJIT_LIBLLVM_PATH`). Jeśli LLVM jest gdzie indziej, ustaw
tę zmienną ręcznie.

### Uruchamianie bez `.bat` (terminal)

```powershell
cd scenariusze\03_poznan_wroclawska
py -m uv run raytracing.py
```

Każdy skrypt ma na początku nagłówek `# /// script` z listą bibliotek. `uv run` czyta go i
przygotowuje środowisko, więc nie trzeba ręcznie robić `venv` ani `pip install`.

---

## Struktura repozytorium

```
sionnaRT/
├── README.md                        ← ten plik
├── dane/                            ← dane wejściowe wspólne dla scenariuszy
│   ├── codebook/                    ← codebook RIS 1-bit 16x8 (CSV + wykresy charakterystyk)
│   │   ├── ris_codebook.csv         ← słowa kodowe: kąt docelowy, kod kolumn, kąt wiązki, poziom
│   │   └── kod_XXdeg.png, przeglad_1D.png   ← charakterystyki z projektu RIS
│   └── osm/map.osm                  ← mapa OpenStreetMap: Poznań, Stary Rynek / pl. Wiosny Ludów
├── scenariusze/
│   ├── 01_ulica_testowa_ris/        ← sztuczna ulica + RIS (codebook) – porównanie bez/z RIS
│   ├── 02_poznan_ziko/              ← Poznań z OSM, aNB przy aptece Ziko – mapa zasięgu
│   └── 03_poznan_wroclawska/        ← Poznań z OSM, aNB celuje w ul. Wrocławską + narzędzia
│                                       (wiązka anteny, ray tracing, punkty odbić, widok z ulicy)
└── archiwum/                        ← pierwsza wersja skryptu (sprzed przeróbek), tylko do wglądu
```

W każdym folderze scenariusza:

| Plik / folder | Co to |
|---|---|
| `README.md` | opis scenariusza, parametry, co jest na wykresach |
| `uruchom.bat` | uruchomienie dwuklikiem (w 03 – menu z wyborem skryptu) |
| `*.py` | skrypty; na górze każdego jest opis i sekcja **PARAMETRY** do zmieniania |
| `results/` | wyniki, nowy podfolder `RRRR-MM-DD_GGMMSS_<opis>/` na każde uruchomienie |
| `scene/` | geometria 3D (PLY + XML) generowana przy każdym uruchomieniu – **nie edytuj, nie ma jej w gicie** |

---

## Co do czego służy

| Scenariusz | Skrypt | Co robi | Główne wyniki |
|---|---|---|---|
| 01 | `ris_scenario.py` | ulica testowa (5 prostokątnych budynków), aNB + RIS z codebooka; liczy zasięg bez i z RIS | `radio_maps.png`, `shadow_zone_paths.png`, `ris_pattern.png`, `render_*.png` |
| 02 | `poznan_scenario.py` | Poznań z OSM, aNB na dachu Kupca Poznańskiego (apteka Ziko); mapa mocy i RSSI | `mapa_mocy_bez_ris.png`, `mapa_rssi_bez_ris.png`, `wysokosci_budynkow.png` |
| 03 | `poznan_scenario.py` | jak 02, ale aNB przesunięty na oś ul. Wrocławskiej | jak w 02 |
| 03 | `wiazka_anteny.py` | charakterystyka anteny aNB (8x8, 3GPP TR 38.901) | `wiazka_3d.png`, `wiazka_przekroje.png`, `wiazka_na_mapie.png` |
| 03 | `raytracing.py` | konkretne ścieżki fal do odbiorników co 25 m na ulicach | `promienie_moc.png`, `promienie_odbicia.png`, `render_promienie_*.png`, `odbiorniki.csv` |
| 03 | `punkty_odbic.py` | same punkty, w których fala odbija się od ścian / dachów / gruntu | `punkty_odbic_*.png` |
| 03 | `widok_z_ulicy.py` | widok z oczu pieszego w wybranych ulicach + punkty odbić + moc w tym miejscu | `widok_<ulica>.png`, `widoki_na_mapie.png` |

---

## Najważniejsze założenia modelu (warto wiedzieć przy interpretacji)

- **Sionna 0.19.2, nie 1.x/2.x.** Klasa `RIS` jest tylko w starej Sionnie (opartej na TensorFlow).
  Nowe `sionna-rt` jej nie ma.
- **Dyfrakcja włączona** (`DIFFRACTION = True` w głównym skrypcie scenariusza). Liczone są ścieżki
  bezpośrednie, odbicia (do `MAX_DEPTH`) i ugięcie fali na krawędziach budynków (narożniki, gzymsy).
  Dzięki temu sygnał „skręca” za róg w ulice poprzeczne. W Sionnie 0.19 dyfrakcja jest
  jednokrotna: jedno ugięcie, bez łączenia z odbiciami na tej samej ścieżce. Obliczenia trwają około
  2× dłużej; `DIFFRACTION = False` przywraca stary model (same odbicia).
- **Materiały:** budynki to beton ITU, grunt to suchy grunt ITU. Bez okien, detali fasad i drzew.
- **Wysokości budynków z OSM:** `building:levels` × 3,5 m. Przy braku danych 12 m (kreskowane
  na `wysokosci_budynkow.png`). Poprawki ręczne: `HEIGHT_OVERRIDE`.
- **Antena aNB 8x8:** mapa pokrycia traktuje ją jako jedną wiązkę w osi anteny (zysk ~26 dBi,
  szerokość ~12°). Stąd wysokie poziomy (np. −15 dBm) w osi wiązki.
- **RSSI** = moc sygnału + szum odbiornika (−174 dBm/Hz + 10log(pasmo) + NF; dla 100 MHz i NF 7 dB
  to −87 dBm). Bez interferencji (jedna komórka).
- **RIS z codebooka:** 1 bit (kolumna „1” = 180°), 16 kolumn × 8 wierszy, rozstaw 0,47λ (dobrany tak,
  żeby odtworzyć kąty wiązek z `ris_codebook.csv`). Sionna nie modeluje charakterystyki pojedynczego
  elementu, więc przy dużych kątach wynik jest nieco optymistyczny.
- **Mały RIS a mapa pokrycia:** mapa pokrycia (ray shooting) może nie widzieć małej płyty (trafia w nią
  ~1 promień na miliony). Dlatego w scenariuszu 01 strefę cienia liczy się dodatkowo dokładnym
  solverem ścieżek (`shadow_zone_paths.png`).

---

## Problemy i rozwiązania

| Objaw | Rozwiązanie |
|---|---|
| `LLVM ... not found` / `variant ... not available` | zainstaluj LLVM (64-bit) albo ustaw `DRJIT_LIBLLVM_PATH` na `...\LLVM\bin\LLVM-C.dll` |
| bardzo długie liczenie | zmniejsz `SAMPLES_PER_TX` albo `RENDER_RES`; ustaw `RENDER_3D = False` |
| „ziarnista” mapa pokrycia | zwiększ `SAMPLES_PER_TX` (wolniej, gładziej) |
| render 3D wisi | nie dodawaj mapy pokrycia do renderu (`coverage_map=` w `render_to_file`) – na CPU trwa to dziesiątki minut |

## Git

```powershell
git add .
git commit -m "opis zmian"
git push
```

Folder `scene/`, cache Pythona i instalator Miniforge są w `.gitignore`.
