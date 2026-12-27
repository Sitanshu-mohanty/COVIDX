# COVID-19 CT Scan Classifier

A PyTorch model that sorts single chest CT slices into three classes: COVID-19 negative, COVID-19 positive and non-informative. It fine-tunes MobileNetV3-Large on 19,685 slices, using a free Google Colab GPU.

**Contents:** [Results](#results) · [Data](#data) · [Model and training](#model-and-training) · [Run it](#run-it) · [Use the trained model](#use-the-trained-model) · [Limitations](#limitations)

![Example slices from each class](assets/ct-examples.png)

> This is a learning project, not a medical device. Do not use it to make decisions about anyone's health.

## Results

**99.73% accuracy** on 2,956 held-out test slices, with 8 errors.

| Split | Accuracy |
|---|---:|
| Train | 99.11% |
| Validation | 99.59% |
| **Test** | **99.73%** |

Training accuracy is measured with the random crops and flips still on, which makes those images harder than the validation and test ones.

| Class (test) | Recall | Precision |
|---|---:|---:|
| `nCT` | 99.67% | 100.00% |
| `pCT` | 99.50% | 99.83% |
| `NiCT` | 100.00% | 99.19% |

The model missed 3 of the 601 COVID-positive test slices, calling all 3 non-informative. Test loss was 0.0101. These scores are likely higher than they would be on new patients; see [Limitations](#limitations).

![Validation accuracy, validation loss and test confusion matrix](assets/results.png)

Predictions on one test slice per class:

![Example predictions](assets/example-predictions.png)

## Data

| Class | Meaning | Images | Train | Validation | Test |
|---|---|---:|---:|---:|---:|
| `nCT` | COVID-19 negative: no signs of COVID-19 pneumonia | 9,979 | 6,985 | 1,496 | 1,498 |
| `pCT` | COVID-19 positive | 4,001 | 2,800 | 600 | 601 |
| `NiCT` | Non-informative: too little lung visible to judge | 5,705 | 3,993 | 855 | 857 |

The slices come from 104 patients, 61 with COVID-19 pneumonia and 43 without, at two hospitals in Wuhan. Negative does not mean healthy: a slice can show no signs of COVID-19 and still come from a patient who had it, or show another condition.

The split is random within each class, with a fixed seed (42). Images are resized to 256 pixels, cropped to 224 x 224 and normalised with ImageNet statistics. Training images also get random crops and horizontal flips.

## Model and training

![Model overview](assets/model.png)

| Setting | Value |
|---|---|
| Loss | Negative log-likelihood on log-softmax outputs |
| Optimizer | AdamW, learning rate 1e-4, weight decay 1e-4 |
| Batch size | 16 |
| Epochs | 25; the final epoch's model is kept |
| Hardware | Google Colab, NVIDIA T4 |

## Run it

**In Colab:** upload `classifier.ipynb`, choose Runtime > Change runtime type > T4 GPU, then Runtime > Run all. The notebook downloads the dataset itself. Set `SAVE_TO_DRIVE = True` to keep progress in Google Drive if the session is cut off. If you change a training setting, delete `last.pth` from the output folder first, or the notebook will resume the earlier run.

The notebook saves the model to `outputs/mobilenet_v3_large.pth`. The trained copy in this repository is in `outputs/checkpoints/`.

**On your own computer:** you need Python, an NVIDIA GPU and about 8 GB of free disk space.

```bash
pip install -r requirements.txt
jupyter notebook classifier.ipynb
```

## Use the trained model

```python
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

ckpt = torch.load("outputs/checkpoints/mobilenet_v3_large.pth", map_location="cpu")
model = models.mobilenet_v3_large(weights=None)
model.classifier = nn.ModuleDict({"net": nn.Sequential(
    nn.Linear(960, 1280), nn.ReLU(), nn.Dropout(0.2), nn.Linear(1280, 3))})
model.load_state_dict(ckpt["state_dict"])
model.classifier = model.classifier["net"]
model.eval()

prepare = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def predict(path):
    x = prepare(Image.open(path).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        p = torch.softmax(model(x), dim=1)[0]
    return {name: float(p[i]) for name, i in ckpt["class_to_idx"].items()}

print(predict("path/to/slice.jpg"))
```

## Repository structure

```
├── classifier.ipynb          Data, training, evaluation
├── classifier.html           The notebook with its outputs, for reading in a browser
├── outputs/checkpoints/      Trained model (17 MB)
├── assets/                   Images used in this README
├── requirements.txt
└── README.md
```

## Limitations

- **The test score is optimistic.** The split is by slice, not by patient. When we split the images at random, about 98% of the test slices had a near-identical twin outside the test set. Accuracy on new patients is likely lower.
- **Two hospitals only.** The model has not been tested on scans from anywhere else.
- **Single slices only.** A real diagnosis uses the whole scan, symptoms and lab results.

## Credits and license

- This project is based on the work of Christian Zimmer (chrispathway).
- Dataset: [CT Scans for COVID-19 Classification](https://www.kaggle.com/datasets/azaemon/preprocessed-ct-scans-for-covid19) by Abu Zahid Bin Aziz, CC BY 4.0, built from [iCTCF](http://ictcf.biocuckoo.cn/) (Ning et al., 2020). `assets/ct-examples.png` and `assets/example-predictions.png` show resized images from it.
- Pretrained weights: MobileNetV3-Large from [torchvision](https://pytorch.org/vision/stable/models/mobilenetv3.html).

No license is granted for the code. The dataset images keep their CC BY 4.0 license.
