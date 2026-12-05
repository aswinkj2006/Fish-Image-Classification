<p align="center">
  <img src="assets/readme/hero.svg" alt="Fish Species Image Classification — Transfer Learning &amp; Streamlit" width="100%" />
</p>

<p align="center">
  <strong>11-class fish species image classification using CNNs and transfer learning (MobileNetV2, VGG16, ResNet50, EfficientNetB0) with a Streamlit inference app.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/TensorFlow-2.19-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow 2.19" />
  <img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/github/last-commit/aswinkj2006/Fish-Image-Classification" alt="Last Commit" />
</p>

---

## Overview

**Fish-Image-Classification** trains and evaluates deep-learning models across 11 fish and seafood categories (`animal_fish`, `animal_fish_bass`, `black_sea_sprat`, `gilt_head_bream`, `hourse_mackarel`, `red_mullet`, `red_sea_bream`, `sea_bass`, `shrimp`, `striped_red_mullet`, and `trout`). It includes the training/evaluation notebooks, serialized MobileNetV2 architecture and weights, sample test images (`samples/`), and a Streamlit prediction interface (`app.py`).

## Features

- **Transfer Learning Comparison**: Evaluates a custom CNN alongside VGG16, ResNet50, MobileNetV2, and EfficientNetB0 in Jupyter notebooks.
- **Interactive Streamlit UI (`app.py`)**: Upload custom fish images or test against bundled sample images (`samples/hb.jpg`, `hm.jpg`, `ss.jpg`, `srm.jpg`).
- **Pre-Trained MobileNetV2 Artifacts**: Includes `mobilenetv2_model.json` and `mobilenetv2.weights.h5`.

## Tech Stack

| Layer | Technology |
|---|---|
| Deep Learning | TensorFlow 2.19, Keras 3.10, `numpy` |
| Web UI & Imaging | Streamlit 1.46, Pillow 11.3 |
| Notebooks | Jupyter Notebook (`Fish Image Classification Aswin K J.ipynb`, `fish_image.ipynb`) |

## Getting Started

```bash
git clone https://github.com/aswinkj2006/Fish-Image-Classification.git
cd Fish-Image-Classification
pip install -r requirements.txt
streamlit run app.py
```

> **Note:** `app.py` currently expects model files under `data/models/` (including `class_names.pkl`), while `mobilenetv2_model.json` and `mobilenetv2.weights.h5` are located at the repository root.

## Project Structure

```text
├── assets/readme/                                # README hero SVG
├── samples/                                      # Sample fish images (hb, hm, ss, srm)
├── Fish Image Classification Aswin K J.ipynb     # Full training & evaluation notebook
├── fish_image.ipynb                              # Secondary experiment notebook
├── app.py                                        # Streamlit inference app
├── mobilenetv2_model.json                        # Saved MobileNetV2 architecture
├── mobilenetv2.weights.h5                        # Saved MobileNetV2 weights
└── requirements.txt                              # Pinned Python dependencies
```

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Aswin K J** — [@aswinkj2006](https://github.com/aswinkj2006)
