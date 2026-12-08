# Porównanie metod statystycznych i głębokich sieci neuronowych w problemie segmentacji guzów mózgu na obrazach MRI

Kod do pracy inżynierskiej (Politechnika Krakowska, 2026). Porównuję GMM z algorytmem EM, las losowy, LATUP-Net i U-Net 2D na danych BraTS 2020 oraz na 882 nowych przypadkach z BraTS 2021.

## Wyniki

Średni Dice (WT, TC, ET):

| Metoda | BraTS 2020, test (n = 38) | BraTS 2021 (n = 882) |
|---|---|---|
| GMM | 0,643 | 0,638 |
| Las losowy | 0,751 | 0,712 |
| LATUP-Net | 0,768 | 0,756 |
| U-Net 2D | 0,834 | 0,875 |

Pozostałe metryki i czasy są w notebookach w folderze `ocena/`.

## Dane

Danych BraTS nie ma w repozytorium. Trzeba je pobrać i wrzucić do:

- `datasets/BraTS2020 Dataset (Training + Validation)/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/`
- `datasets/BraTS2021_Training_Data/`

## Uruchomienie

```
conda env create -f environment.yml
conda activate inzynierka
```

1. `przygotowanie_danych.ipynb`: foldery z danymi i tensory `.pt`. Podział jest wczytywany z `podzial_danych.csv` i lepiej go nie losować od nowa, bo na innym komputerze może wyjść inny.
2. `GMM/GMM(6.1).ipynb`: flagi `PRZELICZ_*` są domyślnie wyłączone, więc notebook tylko wczytuje zapisany model i go ocenia.
3. `las_losowy/las_losowy(1.0).ipynb`
4. `unet 2d/unet_2d(1.0).ipynb`
5. `python LATUP-Net/LATUP_96_wytrenowana.py`: trening LATUP-Net, wagi są w `wagi_LATUP_96_wytrenowana.pth`. Log zaczyna się od `wersja_64_2.py`, bo tak wtedy nazywał się skrypt.
6. `LATUP-Net/dotrenowanie_LATUP.ipynb` (nieudana próba, wag nie używam) i `LATUP-Net/LATUP_ocena.ipynb`
7. `ocena/ocena_wszystkich_metod.ipynb`, `ocena/deduplikacja_BraTS2021_prosta.ipynb`, `ocena/ocena_BraTS2021.ipynb`

Model lasu losowego (265,7 MB) jest za duży na GitHuba, jest w zakładce Releases. Bez niego nie zadziała ocena.
