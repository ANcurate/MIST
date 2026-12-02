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

| Dataset | EEG channels | Classes | Preprocessing |
| --- | ---: | ---: | --- |
| BCI2a | 22 | 4 | Cue-relative [0,4) s at 250 Hz; development-set scalar normalization; SJ-SR |
| BCI2b | 3 | 2 | Cue-relative [0,4) s at 250 Hz; development-set scalar normalization; S&R |
| OpenBMI | 20 | 2 | Both blocks, 200 trials/session; [0,4) s at 250 Hz; trialwise fifth-order 4-30 Hz filter; no z-score; S&R |

SD uses a stratified 75/25 development/test split within a session. BCI2b SD uses its second chronological session. SI uses separate sessions from the same subject. The augmented development pool is split into five stratified folds.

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

## Weights and results

This repository contains source code only. Datasets, pretrained weights, training histories and result files are not included. The examples below require locally available checkpoints.

`out/<dataset>/<SD|SI>/<model>/subXX/foldY/` contains `final_checkpoint.pth` and `history.json` for MIST and the seven baselines. `fold_metrics.csv` and `subject_metrics.csv` contain accuracy and Macro-F1 in percent, including the BCI2a/BCI2b ablations. New training runs are stored under `out/runs/`; the archived inference weights omit training-resumption state.

Load MIST weights on CPU:

```python
import torch
from MIST import MIST
from utils import fused_scores

model = MIST(n_ch=22, n_time=1000, classes=4).eval()
state = torch.load("out/BCI2a/SD/MIST/sub01/fold1/final_checkpoint.pth",
                   map_location="cpu", weights_only=True)
model.load_state_dict(state, strict=True)
x = torch.zeros(2, 1, 22, 1000)  # Replace with preprocessed trials for prediction.
with torch.inference_mode():
    predictions = fused_scores(model(x)).argmax(dim=1)
```

MIST inputs have shape `(trials, 1, channels, 1000)`. For comparison models, run the definition cells in the corresponding notebook, then use its configuration and input adapter:

```python
import torch

config = TRAINING_CONFIGS["BCI2a", "sd"]
model = build_model(config).cpu().eval()
path = f"out/BCI2a/SD/{MODEL}/sub01/fold1/final_checkpoint.pth"
model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True),
                      strict=True)
_, (_, _, x_test, _), _, _ = next(
    comparison_inputs("BCI2a", "sd", [1], "data", seed=config["seed"])
)
x = torch.as_tensor(x_test[:8, None], dtype=torch.float32)
with torch.inference_mode():
    predictions = classifier_scores(model(x)).argmax(dim=1)
```

The comparison input adapters apply EEGConformer's filtering, IFNet's two-band filter bank and DBConformer's padding to 1001 samples. MIST uses fixed fusion; MSVTNet uses its global head. Predictions are zero-based class indices.

## Source and citation

MIST builds on [MSVTNet](https://github.com/SheepTAO/MSVTNet): Liu et al., *MSVTNet: Multi-Scale Vision Transformer Neural Network for EEG-Based Motor Imagery Decoding*, IEEE JBHI (2024), [DOI: 10.1109/JBHI.2024.3450753](https://doi.org/10.1109/JBHI.2024.3450753).

EEGNet, EEGConformer, MSVTNet and MIST's shared encoder components are imported from [dpeeg 0.3.6](https://pypi.org/project/dpeeg/0.3.6/).
