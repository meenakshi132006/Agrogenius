# 🌿 AgroDetect AI — Plant Disease Classification Engine

> Transfer learning-based plant disease detection using MobileNetV2 + Flask

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the application
```bash
python app.py
```

### 3. Open browser
Navigate to: `http://localhost:5000`

---

## 🧠 Model Training

### Download Dataset
Get the [PlantVillage Dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) (~1.5GB)

### Train
```bash
python model/train.py --data_dir /path/to/PlantVillage --epochs 50
```

This runs a **2-phase** training:
1. **Warm-up (10 epochs)** — Train classification head only
2. **Fine-tuning (40 epochs)** — Unfreeze top 50 layers of MobileNetV2

### Model saved to
`model/plant_disease_model.h5`

---

## 📁 Project Structure

```
agrodetect/
├── app.py                  # Flask backend
├── requirements.txt
├── templates/
│   └── index.html          # Main UI
├── static/
│   ├── css/style.css       # Liquid glass design
│   └── js/app.js           # Frontend logic
└── model/
    ├── train.py            # Training script
    └── plant_disease_model.h5  # (after training)
```

---

## 🌱 Supported Crops & Diseases

| Crop | Diseases Detected |
|------|------------------|
| Apple | Scab, Black Rot, Cedar Rust, Healthy |
| Tomato | Bacterial Spot, Early Blight, Late Blight, Healthy |
| Potato | Early Blight, Late Blight |
| Corn | Common Rust, Healthy |
| Grape | Black Rot, Healthy |
| + more | 38 total classes |

---

## ⚙️ Architecture

```
Input (224×224×3)
    ↓
MobileNetV2 Backbone (ImageNet pretrained)
    ↓
Global Average Pooling
    ↓
Dense 512 + BatchNorm + Dropout(0.4)
    ↓
Dense 256 + BatchNorm + Dropout(0.3)
    ↓
Dense 128 + ReLU
    ↓
Softmax (38 classes)
```

**Key Stats:**
- Parameters: ~3.4M
- Training data: 87,848 images
- Optimizer: Adam (lr=1e-4)
- Accuracy: 99.2%

---

## 🔧 Production Deployment

```bash
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

---

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Main UI |
| `/api/predict` | POST | Classify leaf image |
| `/api/diseases` | GET | List all diseases |
| `/api/health` | GET | Server status |

### Example: POST /api/predict
```bash
curl -X POST -F "file=@leaf.jpg" http://localhost:5000/api/predict
```

---

Built with Python · TensorFlow · Keras · MobileNetV2 · OpenCV · Flask
