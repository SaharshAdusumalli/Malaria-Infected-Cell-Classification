# 🦟 Malaria Infected Cell Classification

A deep learning web application that classifies malaria-infected blood cell images using a custom Convolutional Neural Network (CNN) built with PyTorch and served via a Flask API.

---

## 📌 Overview

Malaria is a life-threatening disease caused by parasites that infect red blood cells. This project automates the detection of malaria-infected cells from microscopy images, distinguishing between:

- **Parasitized** – cells infected with the malaria parasite
- **Uninfected** – healthy red blood cells

---

## 🧠 Model Architecture

A custom `MalariaCNN` built with PyTorch:

| Layer | Details |
|-------|---------|
| Conv1 | 3 → 32 filters, 3×3 kernel, padding=1 |
| Conv2 | 32 → 64 filters, 3×3 kernel, padding=1 |
| Conv3 | 64 → 128 filters, 3×3 kernel, padding=1 |
| MaxPool | 2×2, applied after each conv block |
| FC1 | 32768 → 512 |
| Dropout | p=0.5 |
| FC2 | 512 → 1 (binary output via sigmoid) |

**Input size:** 128×128 RGB images  
**Loss:** Binary Cross-Entropy with Logits  
**Optimizer:** Adam

---

## 🗂️ Project Structure

```
MalariaClassification/
├── app.py                          # Flask web server & inference logic
├── MalariaClassificationModel.ipynb # Model training notebook
├── templates/
│   └── index.html                  # Frontend UI
├── malaria_cnn_best.pth            # Trained model weights (not tracked in git)
└── cell_images/                    # Dataset (not tracked in git)
    ├── Parasitized/
    └── Uninfected/
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/SaharshAdusumalli/Malaria-Infected-Cell-Classification.git
cd Malaria-Infected-Cell-Classification

# Install dependencies
pip install torch torchvision flask pillow
```

### Running the App

```bash
python app.py
```

Then open your browser and navigate to `http://127.0.0.1:5000`.

---

## 🖥️ Usage

1. Open the web app in your browser.
2. Upload a microscopy image of a blood cell.
3. The model returns:
   - **Prediction**: `Parasitized` or `Uninfected`
   - **Confidence**: Probability score (0–1)

---

## 📊 Dataset

The model was trained on the [Malaria Cell Images Dataset](https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria) from the NIH, containing:
- ~13,779 parasitized cell images
- ~13,779 uninfected cell images

> **Note:** The dataset and model weights are not included in this repository due to file size. Download the dataset from the link above and train using the provided notebook.

---

## 🔧 API Reference

### `POST /predict`

Upload a cell image for classification.

**Request:** `multipart/form-data` with field `file`

**Response:**
```json
{
  "prediction": "Parasitized",
  "confidence": 0.9231
}
```

---

## 📓 Training

Open `MalariaClassificationModel.ipynb` in Jupyter Notebook or VS Code to retrain the model. The notebook covers:
- Data loading & preprocessing
- Model definition & training loop
- Evaluation & saving the best checkpoint

---

## 🛠️ Tech Stack

- **Deep Learning:** PyTorch, torchvision
- **Web Framework:** Flask
- **Image Processing:** Pillow (PIL)
- **Frontend:** HTML, CSS, JavaScript

---

## 👤 Author

**Saharsh Adusumalli**  
📧 saharsh0201@gmail.com  
🐙 [GitHub](https://github.com/SaharshAdusumalli)

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
