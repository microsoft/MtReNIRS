<div align="center">
    <img src="./assets/mtrenirs-scheme.jpeg" alt="MtReNIRS" width="720">
</div>

<div align="center">


## MtReNIRS: Montage-aligned Transferable Representations for fNIRS

[Models](models/) · [Montage alignment](alignment/) · [Preprint](https://arxiv.org/abs/2610.36159)

</div>

---

MtReNIRS is our most capable fNIRS foundation model to date. It learns
transferable neurovascular representations from large-scale, heterogeneous
functional near-infrared spectroscopy (fNIRS) data. The current model encodes
10-second HbO/HbR windows for downstream neuroimaging and brain-computer
interface research across different channel counts and sensor layouts.

The project also includes **MtSi1005**, an independently installable montage
alignment toolkit that maps heterogeneous sensor layouts into canonical 10-05
space for MtReNIRS inference or standalone geometry workflows.

## Key features

- **Transferable fNIRS representations:** a pretrained spatial-temporal encoder
    for linear probing, few-shot learning, LoRA, and full fine-tuning.
- **Montage-flexible inference:** channel coordinates are encoded in canonical
    10-05 space, allowing variable channel counts and layouts.
- **Low-label adaptation:** the frozen 10-second model provides competitive
    cross-subject transfer and strong within-subject few-shot performance.
- **Modular ecosystem:** install the model and alignment toolkit together or
    use MtSi1005 independently without PyTorch.

## Project structure

```text
MtReNIRS/
├── models/       # Model package, checkpoint, README, tests, and examples
├── alignment/    # Independent MtSi1005 package, README, tests, and examples
└── README.md     # Project overview
```

`models/` publishes `mtrenirs-models` as `mtrenirs.models`; `alignment/`
publishes `mtrenirs-alignment` as `mtrenirs.alignment`. MtSi1005 does not depend
on MtReNIRS or PyTorch, and standardized model inputs do not require the
alignment package.

## Installation

Install both packages for end-to-end development:

```bash

git clone https://github.com/microsoft/MtReNIRS.git

cd MtReNIRS

pip install -e ./alignment -e ./models
```

Or install either component independently:

```bash
pip install -e ./models
pip install -e ./alignment
```

Optional raw SNIRF/MNE and Muse adapters are available through model extras:

```bash
pip install "mtrenirs-models[raw]"
pip install "mtrenirs-models[muse]"
```

## Quickstart

```python
from mtrenirs.alignment import MtSi1005
from mtrenirs.models import MtReNIRS

mapping = MtSi1005.align(
    positions=channel_positions,
    names=channel_names,
    unit="mm",
)

model = MtReNIRS.from_pretrained(
    "mtrenirs-10s",
    ch_types=channel_types,
    ch_pos_1005=mapping.ch_pos_1005,
    ch_pos_1005_valid=mapping.valid,
)

embeddings = model.embed(signal)
```

For alignment-only use:

```python
from mtrenirs.alignment import MtSi1005

mapping = MtSi1005.align(
    positions=channel_positions,
    names=channel_names,
    unit="mm",
)
mapping.save_npz("mapping.npz")
```

The functional alignment API remains available as
`from mtrenirs.alignment import align, load_reference`.

## Command-line tools

```bash
mtrenirs-embed embed recording.npz --output embeddings.npz
mtsi1005 positions.tsv --unit mm --output-dir output
mtsi1005-ui
```

The established `montage-align` and `montage-align-ui` command aliases are also
retained for alignment-tool users.

## Results snapshot

The following results use the current **10-second MtReNIRS configuration**.
Full protocols, subject-level statistics, ablations, and reproducibility
details will accompany the forthcoming paper.

### Cross-subject transfer (LOSO)

Mean ± standard deviation of macro-F1 across held-out subjects. The best
MtReNIRS adaptation result for each dataset is bolded.

| Adaptation | Gunther 2014 (`n=8`) | Shader 2021 (`n=8`) | SujinBak 2019 (`n=30`) |
| --- | ---: | ---: | ---: |
| Linear probe | **0.873 ± 0.078** | 0.445 ± 0.094 | 0.679 ± 0.177 |
| MLP probe | 0.865 ± 0.077 | 0.447 ± 0.103 | 0.672 ± 0.186 |
| LoRA | 0.862 ± 0.052 | 0.437 ± 0.116 | **0.703 ± 0.186** |
| Full fine-tuning | 0.838 ± 0.078 | **0.473 ± 0.056** | 0.702 ± 0.191 |
| Scratch fine-tuning | 0.823 ± 0.077 | 0.402 ± 0.062 | 0.667 ± 0.162 |

### Within-subject few-shot learning

Frozen linear-probe macro-F1. Values are mean ± population standard deviation
across subjects after averaging 50 seeds within each subject.

| Dataset | 2-shot | 4-shot | 6-shot | 8-shot |
| --- | ---: | ---: | ---: | ---: |
| Gunther 2014 | 0.778 ± 0.116 | 0.844 ± 0.095 | 0.875 ± 0.080 | **0.896 ± 0.070** |
| Shader 2021 | 0.391 ± 0.070 | 0.430 ± 0.097 | **0.442 ± 0.119** | 0.431 ± 0.121 |
| SujinBak 2019 | 0.404 ± 0.081 | 0.462 ± 0.119 | 0.500 ± 0.142 | **0.530 ± 0.151** |

### Comparison with State-of-the-Art Supervised & Pretrained Models across Three fNIRS Datasets (cognitive, auditory, motor)

**MtReNIRS-LP achieved the highest mean macro-F1 in 10 of 12 few-shot
settings overall and in all 12 among frozen encoders.** It led all seven
models at 2 and 4 shots on every dataset. LoBrAMamba led on Gunther at
6 and 8 shots.

We reconstructed 10-second trials from the public recordings because the
original processed trials and split files were unavailable. We reevaluated
all seven models on shared splits, so the MtReNIRS-LP scores differ from
those in the original benchmarks above.

Values are **macro-F1 (%)**, reported as mean ± population SD across
participants. For each shot count, we averaged 50 draws per participant
before computing the group statistics. Shots are labeled trials per class.
**Bold** and <ins>underline</ins> mark the highest and second-highest
means in each column before rounding.

#### Gunther 2014 (n = 8)

| Model | LOSO | 2-shot | 4-shot | 6-shot | 8-shot |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Fully supervised** | | | | | |
| [fNIRS-T](https://doi.org/10.1109/JBHI.2022.3140531) | 81.9 ± 6.4 | 59.2 ± 8.8 | 62.5 ± 9.8 | 66.2 ± 10.1 | 67.0 ± 9.5 |
| [fNIRS4D](https://doi.org/10.1109/TIM.2026.3693454) | 76.8 ± 8.0 | 74.4 ± 11.9 | 81.1 ± 10.0 | 84.3 ± 9.2 | 85.9 ± 8.4 |
| [LoBrAMamba](https://doi.org/10.1109/TII.2025.3632147) | 84.1 ± 10.7 | <ins>77.1</ins> ± 9.7 | <ins>84.0</ins> ± 8.3 | **89.0** ± 6.7 | **90.4** ± 5.5 |
| **Pretrained · linear probe** | | | | | |
| [Jung-MAE-LP](https://doi.org/10.1109/BCI65088.2025.10931275) | **85.9** ± 5.3 | 73.3 ± 9.0 | 82.8 ± 8.3 | 87.4 ± 7.1 | 89.3 ± 6.2 |
| [GeoNIRS-Base-LP](https://arxiv.org/abs/2610.17845) | 70.4 ± 15.3 | 69.7 ± 10.8 | 75.3 ± 11.4 | 78.9 ± 10.1 | 80.2 ± 9.5 |
| [GeoNIRS-Large-LP](https://arxiv.org/abs/2610.17845) | 82.5 ± 8.8 | 72.4 ± 11.0 | 79.9 ± 10.1 | 84.3 ± 8.4 | 86.5 ± 7.1 |
| 🔹 **MtReNIRS-LP (ours)** | <ins>84.7</ins> ± 9.1 | **79.3** ± 11.5 | **84.9** ± 9.3 | <ins>88.8</ins> ± 7.1 | <ins>90.0</ins> ± 6.4 |

#### Shader 2021 (n = 8)

| Model | LOSO | 2-shot | 4-shot | 6-shot | 8-shot |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Fully supervised** | | | | | |
| [fNIRS-T](https://doi.org/10.1109/JBHI.2022.3140531) | 41.5 ± 10.6 | 34.4 ± 3.9 | 35.6 ± 6.2 | 37.3 ± 7.0 | 37.7 ± 8.3 |
| [fNIRS4D](https://doi.org/10.1109/TIM.2026.3693454) | 40.8 ± 5.6 | 35.7 ± 3.9 | 38.2 ± 6.6 | 39.6 ± 8.6 | 39.2 ± 10.8 |
| [LoBrAMamba](https://doi.org/10.1109/TII.2025.3632147) | 34.0 ± 5.7 | 37.2 ± 5.2 | <ins>41.1</ins> ± 8.1 | 41.1 ± 9.6 | 41.2 ± 13.2 |
| **Pretrained · linear probe** | | | | | |
| [Jung-MAE-LP](https://doi.org/10.1109/BCI65088.2025.10931275) | <ins>41.6</ins> ± 11.1 | <ins>37.3</ins> ± 5.5 | 40.1 ± 8.3 | 41.0 ± 9.4 | 41.1 ± 11.5 |
| [GeoNIRS-Base-LP](https://arxiv.org/abs/2610.17845) | 38.8 ± 9.2 | 36.5 ± 4.7 | 40.0 ± 7.3 | 40.9 ± 8.5 | 41.0 ± 10.1 |
| [GeoNIRS-Large-LP](https://arxiv.org/abs/2610.17845) | 39.4 ± 6.5 | 37.3 ± 4.5 | 39.9 ± 7.3 | <ins>42.2</ins> ± 8.6 | <ins>41.3</ins> ± 9.9 |
| 🔹 **MtReNIRS-LP (ours)** | **44.8** ± 9.0 | **39.5** ± 7.1 | **42.5** ± 10.0 | **43.4** ± 11.1 | **43.1** ± 12.4 |

#### SujinBak 2019 (n = 30)

| Model | LOSO | 2-shot | 4-shot | 6-shot | 8-shot |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Fully supervised** | | | | | |
| [fNIRS-T](https://doi.org/10.1109/JBHI.2022.3140531) | 66.7 ± 18.9 | 33.2 ± 2.4 | 34.8 ± 3.9 | 36.0 ± 4.7 | 37.6 ± 5.7 |
| [fNIRS4D](https://doi.org/10.1109/TIM.2026.3693454) | 67.2 ± 18.8 | 38.0 ± 5.2 | 42.5 ± 9.1 | 44.7 ± 10.0 | 47.0 ± 12.0 |
| [LoBrAMamba](https://doi.org/10.1109/TII.2025.3632147) | **69.5** ± 19.1 | <ins>40.8</ins> ± 7.5 | <ins>46.7</ins> ± 11.8 | <ins>50.4</ins> ± 14.5 | <ins>53.7</ins> ± 16.5 |
| **Pretrained · linear probe** | | | | | |
| [Jung-MAE-LP](https://doi.org/10.1109/BCI65088.2025.10931275) | 64.7 ± 17.1 | 36.7 ± 4.3 | 40.2 ± 6.5 | 42.9 ± 8.5 | 45.0 ± 9.7 |
| [GeoNIRS-Base-LP](https://arxiv.org/abs/2610.17845) | 56.8 ± 13.0 | 35.3 ± 3.2 | 38.1 ± 5.2 | 40.3 ± 6.5 | 41.6 ± 7.7 |
| [GeoNIRS-Large-LP](https://arxiv.org/abs/2610.17845) | 58.5 ± 15.1 | 36.7 ± 4.1 | 39.9 ± 6.4 | 42.7 ± 8.8 | 44.9 ± 9.9 |
| 🔹 **MtReNIRS-LP (ours)** | <ins>67.6</ins> ± 17.9 | **41.4** ± 8.9 | **47.0** ± 12.1 | **51.3** ± 14.2 | **53.8** ± 15.7 |

<details>
<summary>Evaluation protocol</summary>

- **Cross-subject (LOSO).** All seven models shared the same 46 folds,
  including validation participants. We trained for 50 epochs per fold and
  evaluated the checkpoint with the highest validation macro-F1 on the
  held-out participant.
- **Within-subject few-shot.** All seven models shared the same 9,200
  support/test splits. We used 200 full-batch updates per draw and evaluated
  on the remaining trials from the same participant. Both protocols used
  AdamW with an initial learning rate and weight decay of 0.0001 each.
- **Fully supervised.** We trained fNIRS-T, fNIRS4D and LoBrAMamba from
  scratch. For fNIRS4D, we used the cross-subject branch for LOSO and the
  within-subject branch for few-shot evaluation.
- **Pretrained.** We froze each encoder and trained a new linear probe (LP).
  Jung-MAE-LP uses the [GeoNIRS team's reimplementation](https://github.com/GeoNIRS/GeoNIRS/blob/81f8995e5c3aa6b70e55812b194fc04e4e7ea5b7/checkpoint/jung_mae.pt)
  of Jung et al.'s MAE. For SujinBak, we averaged GeoNIRS features across
  four source–detector assignments consistent with the published channel
  layout before fitting the linear probe.
  Input signals, sampling rates and geometry varied by model.

</details>

### Few-shot gains at matched update budgets

In a separate comparison, we used the same 9,200 reconstructed support/test
splits for both methods. MtReNIRS-LP trained a linear head on the frozen
encoder. Scratch-FT trained the same encoder architecture and a classification
head from random initialization. We evaluated both methods after 50 and 200
full-batch AdamW updates per draw.

**MtReNIRS-LP achieved higher mean macro-F1 in all 12 few-shot settings at
both update budgets.** Each entry shows the difference in percentage points
(MtReNIRS-LP minus Scratch-FT), calculated before rounding. Shots are per class.

| Dataset | Updates | 2-shot | 4-shot | 6-shot | 8-shot |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gunther 2014 | 50 | +8.08 | +8.54 | +8.11 | +7.49 |
| Gunther 2014 | 200 | +8.07 | +8.49 | +8.51 | +8.13 |
| Shader 2021 | 50 | +3.73 | +3.72 | +3.67 | +3.61 |
| Shader 2021 | 200 | +3.75 | +4.32 | +4.10 | +4.65 |
| SujinBak 2019 | 50 | +5.91 | +8.60 | +10.25 | +10.65 |
| SujinBak 2019 | 200 | +6.42 | +9.74 | +11.96 | +13.01 |

### Previously reported accuracy on Gunther 2014

This table reports within-subject **accuracy** for mental arithmetic vs. rest.
The MtReNIRS row comes from our original evaluation. The MAE, SSCL and
SleepFM values come from our earlier comparison citing
[Jung et al.](https://doi.org/10.1109/BCI65088.2025.10931275).
We did not train those three models for this table. The SSCL and SleepFM
links identify the original sleep studies. Differences in preprocessing and
evaluation protocols limit direct comparisons.

| Pretrained model | 2-shot | 4-shot | 6-shot | 8-shot |
| --- | ---: | ---: | ---: | ---: |
| 🔹 **MtReNIRS-LP (ours)** | **0.78 ± 0.11** | **0.85 ± 0.09** | **0.88 ± 0.08** | **0.90 ± 0.07** |
| [MAE](https://doi.org/10.1109/BCI65088.2025.10931275) | 0.67 ± 0.26 | 0.67 ± 0.12 | 0.75 ± 0.10 | 0.75 ± 0.10 |
| [SSCL](https://doi.org/10.1109/IJCNN52387.2021.9533305) | 0.70 ± 0.12 | 0.73 ± 0.13 | 0.69 ± 0.22 | 0.69 ± 0.22 |
| [SleepFM](https://doi.org/10.48550/arXiv.2405.17766) | 0.75 ± 0.06 | 0.62 ± 0.09 | 0.60 ± 0.07 | 0.58 ± 0.13 |


### Downstream Test datasets

The following datasets are used only for downstream evaluation and are not included in [pretraining dataset sources](https://github.com/microsoft/MtReNIRS-Montage-aligned-Transferable-Representations-for-fNIRS-/tree/main/alignment#original-pretraining-dataset-sources).

| Dataset | Original data source |
| --- | --- |
| Gunther2014 | G. Bauernfeind, R. Scherer, G. Pfurtscheller, and C. Neuper, “Single-trial classification of antagonistic oxyhemoglobin responses during mental arithmetic,” *Medical & Biological Engineering & Computing*, vol. 49, no. 9, pp. 979–984, 2011. [Online]. Available: https://doi.org/10.1007/s11517-011-0792-5 |
| Shader2021 | M. J. Shader, R. Luke, N. Gouailhardou, and C. M. McKay, “The use of broad vs restricted regions of interest in functional near-infrared spectroscopy for measuring cortical activation to auditory-only and visual-only speech,” *Hearing Research*, vol. 406, p. 108256, 2021. [Online]. Available: https://doi.org/10.1016/j.heares.2021.108256 |
| SujinBak2019 | S. Bak, J. Park, J. Shin, and J. Jeong, “Open-access fNIRS dataset for classification of unilateral finger- and foot-tapping,” *Electronics*, vol. 8, no. 12, p. 1486, 2019. [Online]. Available: https://doi.org/10.3390/electronics8121486 |



## Documentation

- [MtReNIRS model guide](models/README.md)
- [MtSi1005 alignment tookit guide](alignment/README.md)
- [Model quickstart notebook](models/examples/MtReNIRS_quickstart.ipynb)
- [Montage alignment examples](alignment/examples_opensource_fnirs/pretraining_montage_examples.ipynb)

## Citation

If you use MtReNIRS, please cite the accompanying paper. It has been submitted
to the IEEE Open Journal of Signal Processing (OJSP) as part of the ICASSP 2027
track; the decision is pending, so publication details will be added when
available.

> Tony Chae, Kleanthis Avramidis, Dimitra Emmanouilidou, and Ivan J. Tashev,
> “MtReNIRS: A Self-Supervised Foundation Model for Transferable Neurovascular
> Representations,” submitted to *IEEE Open Journal of Signal Processing* as
> part of the ICASSP 2027 track.

```bibtex
@misc{chae2026mtrenirsselfsupervisedfoundationmodel,
      title={MtReNIRS: A Self-Supervised Foundation Model for Transferable Neurovascular Representations}, 
      author={Tony Chae and Kleanthis Avramidis and Dimitra Emmanouilidou and Ivan J. Tashev},
      year={2026},
      eprint={2610.36159},
      archivePrefix={arXiv},
      primaryClass={eess.SP},
      url={https://arxiv.org/abs/2610.36159}, 
}
```


## Project policies

- Contributions: [CONTRIBUTING.md](CONTRIBUTING.md)
- Code of conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- Security reporting: [SECURITY.md](SECURITY.md)
- MIT license: [LICENSE.txt](LICENSE.txt)
- Third-party software notices: [NOTICE](NOTICE)

## Privacy

MtReNIRS does not implement project-specific telemetry or transmit research
inputs and outputs to its maintainers. The optional Streamlit interface may
send framework-level usage statistics under Streamlit's default configuration.
See [PRIVACY.md](PRIVACY.md) for scope, local and remote deployment behavior,
and opt-out instructions.
