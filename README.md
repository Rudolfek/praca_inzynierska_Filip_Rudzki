# Porównanie metod statystycznych i głębokich sieci neuronowych w problemie segmentacji guzów mózgu na obrazach MRI

Kod do pracy inżynierskiej (Politechnika Krakowska, 2026). Porównano w niej cztery metody segmentacji guza mózgu w regionach WT, TC i ET: model mieszanin gaussowskich (GMM) uczony algorytmem EM, las losowy, sieć LATUP-Net i U-Net 2D. Wszystkie metody uczono na zbiorze BraTS 2020. Później sprawdzono je jeszcze na 882 przypadkach z BraTS 2021, których nie ma w BraTS 2020.

## Wyniki

Średni Dice z regionów WT, TC i ET:

| Metoda | BraTS 2020, zbiór testowy (n = 38) | BraTS 2021, nowe przypadki (n = 882) |
|---|---|---|
| GMM | 0,643 | 0,638 |
| Las losowy | 0,751 | 0,712 |
| LATUP-Net | 0,768 | 0,756 |
| U-Net 2D | 0,834 | 0,875 |

IoU, HD95, wyniki dla pacjentów z regionem ET, czasy segmentacji i zużycie pamięci są w `ocena/ocena_wszystkich_metod.ipynb`. Te same tabele dla BraTS 2021, razem z 95% przedziałami ufności średniego Dice, są w `ocena/ocena_BraTS2021.ipynb`.

## Zawartość

| Plik / folder | Co zawiera |
|---|---|
| `przygotowanie_danych.ipynb` | podział pacjentów na zbiory 294 / 36 / 38, mapa nałożeń guzów, według której wybrano wycinek 128³, foldery `raw` i tensory `.pt` |
| `podzial_danych.csv` | podział pacjentów używany przez wszystkie notebooki |
| `GMM/` | notebook `GMM(6.1).ipynb` (maska z etapu 1, dobór liczby składowych K, trening pięciu modeli, ocena) i zapisany model `GMM_6.1_model.npz` |
| `las_losowy/` | notebook `las_losowy(1.0).ipynb` (strojenie, trening, ocena) i plik `las_losowy_1.0_wyniki.npz` z wybranymi parametrami |
| `LATUP-Net/` | skrypt treningowy `LATUP_96_wytrenowana.py` z logiem `logi_treningu_LATUP.txt`, wagi `wagi_LATUP_96_wytrenowana.pth`, próba dotrenowania i notebook `LATUP_ocena.ipynb` |
| `unet 2d/` | notebook `unet_2d(1.0).ipynb` (trening, ocena, liczba parametrów), wagi `unet2d_najlepsze.pth` i wyniki dla każdego pacjenta |
| `ocena/` | wspólna ocena wszystkich metod na BraTS 2020, usunięcie duplikatów z BraTS 2021, ocena na BraTS 2021 i zapisane wyniki |
| `environment.yml` | środowisko conda |

## Dane

Licencja BraTS nie pozwala udostępniać danych dalej, więc nie ma ich w repozytorium. Po pobraniu trzeba je umieścić w folderze `datasets/`:

- `datasets/BraTS2020 Dataset (Training + Validation)/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/`
- `datasets/BraTS2021_Training_Data/` (potrzebne tylko do oceny na BraTS 2021)

Notebooki same szukają katalogu głównego repozytorium. Idą w górę od bieżącego folderu, aż znajdą `podzial_danych.csv` (`przygotowanie_danych.ipynb` szuka `environment.yml`, bo przy losowaniu podziału od nowa plik CSV może jeszcze nie istnieć). Można je więc uruchamiać z ich własnych podfolderów.

## Środowisko i sprzęt

```
conda env create -f environment.yml
conda activate inzynierka
```

Obliczenia wykonano na komputerze z procesorem Apple M1 Pro (8 wątków, 16 GB RAM). Sieci liczono na zintegrowanym GPU przez backend `mps`, a gdy nie jest dostępny, kod przechodzi na `cpu`. Notebook U-Net 2D i oba notebooki oceny ustawiają `PYTORCH_ENABLE_MPS_FALLBACK=1`. GMM i las losowy działają wyłącznie na procesorze. Las uczy się z `n_jobs=-1`. W GMM 8 wątków służy do wczytywania danych i liczenia masek etapu 1 podczas strojenia w Optunie, a sam algorytm EM korzysta z domyślnej liczby wątków NumPy.

## Kolejność uruchamiania

1. `przygotowanie_danych.ipynb`. Domyślnie (`PRZELICZ_PODZIAL = False`) wczytuje dołączony `podzial_danych.csv`, tworzy foldery `datasets/podzial/*/raw` z dowiązaniami twardymi do plików BraTS i zapisuje tensory `.pt`. Ponowne losowanie podziału (`PRZELICZ_PODZIAL = True`) może na innym komputerze dać inny wynik. Numer pacjenta zależy od kolejności, w jakiej system plików zwraca foldery, a podział robiono na macOS (APFS). Do odtworzenia wyników z pracy trzeba używać dołączonego pliku CSV.
2. Trening metod, w dowolnej kolejności:
   - `GMM/GMM(6.1).ipynb`. Flagi `PRZELICZ_ETAP1`, `PRZELICZ_K` i `PRZELICZ_MODELE` są domyślnie wyłączone. Notebook wczytuje wtedy zapisane parametry i model `GMM_6.1_model.npz` i liczy tylko ocenę. Wyjścia komórek etapu 1, doboru K i treningu pochodzą z pełnych przebiegów z włączonymi flagami.
   - `las_losowy/las_losowy(1.0).ipynb`. Cały notebook trwa około 25 minut i zapisuje model `las_losowy_1.0_model.joblib`.
   - `unet 2d/unet_2d(1.0).ipynb`.
   - LATUP-Net: `python LATUP-Net/LATUP_96_wytrenowana.py`. Skrypt zapisuje najlepsze wagi jako `najlepszy.pth` w bieżącym folderze, w repozytorium jest to plik `wagi_LATUP_96_wytrenowana.pth`. Pierwsza linia logu to `python wersja_64_2.py`, bo w czasie treningu skrypt nazywał się jeszcze `wersja_64_2.py`. Potem `LATUP-Net/dotrenowanie_LATUP.ipynb` (próba dotrenowania, jej wag nie użyto w pracy) i `LATUP-Net/LATUP_ocena.ipynb`.
3. Ocena: `ocena/ocena_wszystkich_metod.ipynb`, następnie `ocena/deduplikacja_BraTS2021_prosta.ipynb` i `ocena/ocena_BraTS2021.ipynb`. Ostatni notebook liczył się około 7 godzin.

## Model lasu losowego

Plik `las_losowy_1.0_model.joblib` ma 265,7 MB, a GitHub nie przyjmuje plików większych niż 100 MB. Model jest do pobrania w zakładce Releases. Można go też odtworzyć notebookiem `las_losowy/las_losowy(1.0).ipynb`, bo ziarno losowania jest stałe. Bez tego pliku nie da się uruchomić notebooków z folderu `ocena/`.
