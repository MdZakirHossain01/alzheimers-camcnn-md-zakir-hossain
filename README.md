# CAM-CNN for four-class Alzheimer's MRI image classification

> **Research code only.** This is an exploratory research model, not a clinical diagnostic device.
> It is not clinically validated. It cannot diagnose Alzheimer's disease and cannot determine
> anyone's cognitive status.

A reimplementation of the model described in *"A Novel Classification Scheme for Early
Alzheimer's Disease (AD) Severity Diagnosis Using Deep Features of a Hybrid Cascade Attention
Architecture"* by Robel Sharma, Shampa Banik, Md Zakir Hossain, Md Firoz Kabir, Sanjog Thapa,
Mohammad Aman Ullah Khan, Anwar Hossain, Roise Uddin and Girigula Durga Bhavani.

Repository maintained by **Md Zakir Hossain**. The method belongs to the paper's authors. This
is not the code that produced the published numbers, and it does not claim to reproduce them.

## Read this first

The published figures (about 95% accuracy) were **not** obtained here on images the model had not
effectively seen. Two findings from the data audit:

- In a random image-level split of the augmented folder, 57.3% of test images have a near copy
  (thumbnail correlation at least 0.99) in training, and 68 test files are byte-identical to a
  training file.
- The original images include only 64 Moderate Demented files, while the paper's confusion matrix
  implies 480 Moderate Demented test images.

See [reproducibility notes](reports/reproducibility_notes.md) for every assumption made and every
equation that had to be interpreted.

## Model

Two ImageNet-pretrained streams (VGG16 and ResNet-34 here), 1x1 convolutions to a shared width, a
spatial confusion attention mask computed from the first stream and applied to it, summed pooled
features, and a softmax over four classes. Training adds a spatial mask loss, a cross-network
similarity loss and a rank loss. Baselines: VGG16, VGG19, ResNet-50 and CNN with plain attention.

## Data

Kaggle [`uraninjo/augmented-alzheimer-mri-dataset`](https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset)
(LGPL-3.0), downloaded 2026-12-14. Archive SHA-256:
`87b0be89d24a55d03da8774129a924588c7841b14cb44cebe9865851028edbf4`.

The paper gives no dataset link. This source was chosen because its augmented folder matches all
four class counts in the paper. The authors have not confirmed it. Images are not stored in this
repository.

| Class | Original | Augmented |
|---|---|---|
| Non-Demented | 3,200 | 9,600 |
| Very Mild Demented | 2,240 | 8,960 |
| Mild Demented | 896 | 8,960 |
| Moderate Demented | 64 | 6,464 |

## Two evaluation protocols

| Protocol | Data | Split | Use |
|---|---|---|---|
| `original` | 6,400 originals | whole blocks of near-identical images; augmentation on training only | the honest estimate |
| `augmented` | 33,984 augmented | random images, 80/10/10 | shows the effect of leakage |

The dataset has no patient identifiers. Blocks are inferred from image similarity: 200 blocks of
32 images, of which only 2 are Moderate Demented. So `original` has no Moderate Demented
validation images, and its Moderate Demented result says nothing about new patients.

## Run

Python 3.10 to 3.12. A GPU is needed for practical training times.

```bash
pip install -e ".[dev]"
make data                                  # download, verify checksum, unzip
python -m alzheimers_camcnn validate       # data audit and split manifests
python -m alzheimers_camcnn train --model camcnn --protocol original --fold 0
python -m alzheimers_camcnn experiments    # every planned run; skips finished ones
python -m alzheimers_camcnn report         # tables and figures from saved runs
python -m alzheimers_camcnn evaluate --predictions artifacts/predictions/<run>.csv
```

Without `pip install -e .`, set `PYTHONPATH=src`.

### Demo

```bash
python app.py --checkpoint artifacts/checkpoints/original__camcnn__fold0.pt
```

Serves on `127.0.0.1` only. Checkpoints are not committed, so train first. The demo output is not
a diagnosis.

## Results (interim)

Runs are still in progress. The finished ones, in percent, generated from `artifacts/metrics/`:

| Model | Protocol | Fold | Accuracy | Macro F1 |
|---|---|---|---|---|
| camcnn | original | 0 | 45.88 | 30.89 |
| cnn_attention | original | 0 | 57.77 | 37.19 |
| resnet | original | 0 | 47.87 | 33.01 |
| vgg16 | original | 0 | 52.44 | 32.72 |
| vgg19 | original | 0 | 49.24 | 31.07 |

The paper reports 90.86% to 93.73% accuracy for the baselines and 95.04% for CAM-CNN.
Data audit tables are in [tables/](tables/).

## Tests

```bash
python -m compileall -q src app.py
pytest -q
ruff check src tests app.py
```

## Limitations

- No patient identifiers, scanner metadata or clinical variables.
- Two-dimensional slices from one public dataset; no external validation.
- One random seed. Five folds only for CAM-CNN and CNN with attention under `original`.
- Attention maps and Grad-CAM show where a network responds, not anatomy that causes disease.

## Licence

Code: [MIT](LICENSE). The article and the dataset keep their own terms and are not included.
