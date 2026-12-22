# Project 13: Tomato Leaf-Disease Classifier

**Catalog no. 13 | Tier 3 – Advanced | CSE381 Computer Vision, MSA University, Fall 2026**

Recognises seven tomato leaf diseases and healthy leaves, and compares a classical method with transfer learning.

> **Data status:** trained and tested on the public PlantVillage dataset. It has not been tested on my own leaf photos yet.

![Activation maps](screenshots/activation_maps.jpg)

## 1. Problem and objectives

Tomato is a major Egyptian crop, and early disease recognition helps farmers act in time. The goals are to:

1. build a classical baseline with colour and texture features and kNN,
2. build a transfer-learning classifier from a pretrained CNN,
3. measure the difference fairly,
4. check **what the models really look at**.

## 2. Dataset

[PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) (CC BY-SA 3.0), 8 tomato classes, 2,015 photos of 504 leaves.

| Split | Photos per class | Total |
|---|---|---|
| Train | 176 | 1,408 |
| Validation | 35–36 | 287 |
| Test | 40 | 320 |

**The split is by leaf, not by photo.** PlantVillage has about four photos of each leaf. A random split would put the same leaf in training and test and give inflated results. Two tomato classes (target spot, mosaic virus) had too few photos with a known leaf identity and were left out.

## 3. Methods

| | Classical | Transfer learning |
|---|---|---|
| Features | HSV histograms, local binary patterns, co-occurrence statistics (90 values) | 1,024 features from MobileNet trained on ImageNet |
| Trained part | kNN on standardised features | New dropout + softmax layer |
| Frozen part | – | The whole backbone |

MobileNet was chosen because it is small (17 MB) and runs without a GPU.

## 4. Hyperparameter experiments

All choices were made on the validation set. The test set was used once, at the end.

| Exp. | Parameters | Tested | Best | Validation accuracy |
|---|---|---|---|---|
| E1 | kNN features | colour, texture, both | both | 81.5 % |
| E1 | k | 1, 3, 5, 7, 11, 21 | 5 | |
| E1 | Distance | Euclidean, Manhattan | Manhattan | |
| E2 | Learning rate | 0.0001, 0.001, 0.01 | 0.001 | 89.5 % |
| E2 | Dropout | 0, 0.3, 0.5 | 0.5 | |
| E2 | Flipped copies | yes, no | no | |

![Hyperparameters](screenshots/hyperparameters.png)

Colour and texture together beat either one alone. A learning rate of 0.0001 was still improving when training stopped at 60 epochs. The best CNN settings differ by only a few validation photos, so the exact dropout value matters little. Full tables: [`experiments/`](experiments).

## 5. Results on the test set

| Model | Accuracy | Macro F1 |
|---|---|---|
| Colour/texture + kNN | 82.8 % | 0.826 |
| **MobileNet transfer learning** | **93.4 %** | **0.935** |
| **Difference** | **+10.6 points** | **+0.109** |

![Confusion matrices](screenshots/confusion_matrices.png)

The CNN mostly confuses early and late blight, which both cause brown areas. Three of the five most confident mistakes show the same leaf.

## 6. Creative part: can these numbers be trusted?

**Bias test.** A kNN that sees only **8 pixels from the photo border**, never the disease, still reaches **53.4 %**. Guessing gives 12.5 %. So the background and lighting reveal part of the answer, because each disease was photographed in its own session. The 93.4 % will therefore not carry over directly to field photos.

**Robustness test.** Same test leaves, changed photo conditions, no retraining:

![Robustness](screenshots/robustness.png)

- kNN depends on exact colours: warm light cuts it to 41 %, while the CNN keeps 89 %.
- Blur hurts both, because spots and mites are small.
- **Rotation is a CNN weakness (65 %).** kNN features hardly change with rotation.

**Activation maps.** The app shows which areas influenced the answer. For some leaves these include the background, which supports the bias test.

## 7. Limitations and next steps

- Single leaves on a plain background; real field photos will be harder.
- No own photographs yet. Photos of unknown leaves can only be shown as examples, not counted as accuracy.
- A disease outside the 8 classes is still forced into one of them.
- Next: train with rotated and blurred copies, replace backgrounds, fine-tune the last backbone layers, publish the app on Hugging Face Spaces (stretch goal).

## 8. Installation and use

Python 3.13 and Git, from this folder:

```bash
pip install -r requirements.txt
streamlit run app.py            # upload a leaf photo
python src/get_data.py          # download the photos listed in dataset/splits.csv
python src/train.py             # tuning, test and robustness (about 10 minutes on a laptop CPU)
python src/figures.py
python -m pytest tests
```

The photos and the backbone are downloaded, not stored here. The trained layer is in `models/head.npz`.

## 9. References

- D. Hughes and M. Salathé, "An open access repository of images on plant health", 2015 (PlantVillage).
- A. Howard et al., "MobileNets", 2017. Weights: [keras-applications](https://github.com/fchollet/deep-learning-models/releases).
- B. Zhou et al., "Learning Deep Features for Discriminative Localization", 2016 (activation maps).
