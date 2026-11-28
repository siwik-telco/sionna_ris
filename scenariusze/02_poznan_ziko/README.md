# Scenariusz 02 – Poznań, aNB przy aptece Ziko

Prawdziwa zabudowa z OpenStreetMap (`dane/osm/map.osm`): okolice Starego Rynku, pl. Wiosny Ludów,
ul. Wrocławskiej, Gołębiej i Koziej. aNB stoi na dachu Kupca Poznańskiego (21 m + maszt 3 m)
w miejscu apteki Ziko i patrzy na północ, w stronę Starego Rynku. Skrypt liczy mapę zasięgu **bez RIS**.

To pierwsza wersja ustawienia aNB. Ulepszona wersja, z aNB celującym w ul. Wrocławską, jest
w scenariuszu 03.

## Uruchomienie

Dwuklik na **`uruchom.bat`** albo `py -m uv run poznan_scenario.py`. Liczenie trwa około 2 minut.

## Pliki

| Plik | Co to |
|---|---|
| `poznan_scenario.py` | scenariusz: OSM → scena 3D → aNB → mapa mocy i RSSI → render 3D |
| `uruchom.bat` | uruchomienie dwuklikiem |
| `results/` | wyniki; nowy podfolder `<data>_bez_ris_<moc>dBm/` na każde uruchomienie |

## Najważniejsze parametry (sekcja PARAMETRY w `poznan_scenario.py`)

| Parametr | Domyślnie | Znaczenie |
|---|---|---|
| `TX_POWER_DBM` | 50 | moc na wyjściu anteny [dBm] |
| `BANDWIDTH_HZ`, `NOISE_FIGURE_DB` | 100 MHz, 7 dB | pasmo i szumy odbiornika; szum = −87 dBm (do RSSI) |
| `ANB_LATLON` | apteka Ziko | położenie aNB (szerokość, długość geograficzna) |
| `ANB_HEIGHT`, `ANB_MAST` | `None`, 3 m | wysokość aNB: `None` = dach budynku + maszt; albo liczba w metrach |
| `ANB_LOOK_AT_LATLON` | na północ | punkt, w który celuje antena |
| `FLOOR_H`, `DEFAULT_BUILDING_H` | 3,5 m, 12 m | wysokość piętra; wysokość budynku bez danych w OSM |
| `HEIGHT_OVERRIDE` | `{}` | ręczne wysokości: `{"id drogi OSM": metry}` |
| `SAMPLES_PER_TX` | 5·10⁶ | liczba promieni; więcej = gładsza mapa, ale wolniej |
| `DIFFRACTION` | `True` | ugięcie fali na krawędziach budynków (sygnał za rogiem); `False` = same odbicia, ~2× szybciej |

## Wyniki

| Plik | Co pokazuje |
|---|---|
| `mapa_mocy_bez_ris.png` | moc odbierana P_rx [dBm] na wysokości 1,5 m; szare = brak sygnału |
| `mapa_rssi_bez_ris.png` | RSSI [dBm] na ulicach (sygnał + szum); najciemniejszy kolor = sam szum |
| `wysokosci_budynkow.png` | wysokości budynków użytych w symulacji; kreskowane = brak danych w OSM |
| `render_top.png`, `render_z_poludnia.png` | render 3D sceny |
| `mapa_bez_ris.npz` | surowe dane (path gain, współrzędne komórek, RSSI) do własnej analizy w Pythonie |
