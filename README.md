# MIST

Multiscale Increment and Spectral-prior Transformer for motor-imagery EEG decoding.

![MIST architecture](MIST_Arch.png)

## Setup

```sh
conda env create -f environment.yml
conda activate mist
jupyter lab
```

## Data

Obtain [BCI Competition IV data](https://www.bbci.de/competition/iv/) and [OpenBMI](https://doi.org/10.1093/gigascience/giz002). BCI2b is loaded through MOABB.

For OpenBMI, set `subject` and both session paths in `Preprocessing_OpenBMI.ipynb`. Prepare subjects in order, from 1 to the highest subject you will run (up to 54).

```text
data/
  BCI2a/gdf/                     # A01T.gdf, A01E.gdf, ...
  BCI2a/true_labels/             # A01T.mat, A01E.mat, ...
  OpenBMI_raw/                  # official session MAT files
  OpenBMI/                      # subject01.npz, subject01.json, ...
  mne/                          # MOABB cache
```

## Training

Run notebooks from the repository root. Select the dataset, protocol and subjects, then uncomment the final call.

| Model | Notebook |
| --- | --- |
| MIST | [train_MIST.ipynb](train_MIST.ipynb) |
| MSVTNet | [train_MSVTNet.ipynb](train_MSVTNet.ipynb) |
| EEGNet | [train_EEGNet.ipynb](train_EEGNet.ipynb) |
| EEGConformer | [train_EEGConformer.ipynb](train_EEGConformer.ipynb) |
| ATCNet | [train_ATCNet.ipynb](train_ATCNet.ipynb) |
| IFNet | [train_IFNet.ipynb](train_IFNet.ipynb) |
| DMSACNN | [train_DMSACNN.ipynb](train_DMSACNN.ipynb) |
| DBConformer | [train_DBConformer.ipynb](train_DBConformer.ipynb) |

`subjects=None` selects all subjects. MIST defaults are 1500/600 epochs for stages 1/2, patience 100, Adam at 0.001, batch size 64/128 for SD/SI, and seed 42. EEGConformer uses learning rate 0.0001 and SI patience 150. Use a separate `output_root` when changing subjects, folds, seed or training settings; resume with the original configuration.

[Ablations](ablation_MIST.ipynb) cover BCI2a/BCI2b SD/SI:

| Variant | Change |
| --- | --- |
| `wo_smdc` | Independent cumulative convolutions with SPM |
| `wo_spm` | Shared differences without SPM |
| `noaug` | Development pool without augmentation |
| `cumulative` | Shared cumulative responses with SPM |
| `independent_diff` | Independent convolutions initialized from mother-kernel crops, followed by differences |
| `reverse_spm` | Reversed scale/band pairing |
| `K2`, `K3`, `K5` | Two-, three- and five-branch scale/band designs |
