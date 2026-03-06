from flask import Flask, render_template, request, jsonify
import numpy as np
import base64
import io
import os
import json
import random
import time

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# ─────────────────────────────────────────────
# Disease metadata (matches PlantVillage classes)
# ─────────────────────────────────────────────
DISEASE_INFO = {
    "Apple___Apple_scab": {
        "display": "Apple Scab",
        "plant": "Apple",
        "severity": "Moderate",
        "description": "Fungal disease caused by Venturia inaequalis. Appears as olive-brown spots on leaves and fruit.",
        "treatment": ["Apply fungicides (captan, myclobutanil)", "Remove infected leaves", "Improve air circulation", "Prune in dry weather"],
        "prevention": ["Plant resistant varieties", "Apply dormant sprays", "Avoid overhead irrigation"],
        "color": "#f59e0b"
    },
    "Apple___Black_rot": {
        "display": "Apple Black Rot",
        "plant": "Apple",
        "severity": "High",
        "description": "Caused by Botryosphaeria obtusa. Creates brown lesions that expand into large rotted areas on fruit and leaves.",
        "treatment": ["Remove mummified fruits", "Apply copper-based fungicides", "Prune dead wood", "Sanitize tools"],
        "prevention": ["Maintain orchard hygiene", "Apply preventive fungicides", "Avoid tree stress"],
        "color": "#ef4444"
    },
    "Apple___Cedar_apple_rust": {
        "display": "Cedar Apple Rust",
        "plant": "Apple",
        "severity": "Moderate",
        "description": "Fungal disease requiring both apple and cedar/juniper hosts. Yellow-orange spots appear on leaves.",
        "treatment": ["Apply myclobutanil fungicides", "Remove nearby juniper hosts", "Apply protective sprays at petal fall"],
        "prevention": ["Plant resistant varieties", "Remove cedar/juniper within 300m", "Monitor weather conditions"],
        "color": "#f97316"
    },
    "Apple___healthy": {
        "display": "Healthy",
        "plant": "Apple",
        "severity": "None",
        "description": "The apple plant appears healthy with no signs of disease or stress.",
        "treatment": ["No treatment needed"],
        "prevention": ["Continue regular monitoring", "Maintain proper nutrition", "Ensure adequate water"],
        "color": "#22c55e"
    },
    "Tomato___Bacterial_spot": {
        "display": "Bacterial Spot",
        "plant": "Tomato",
        "severity": "High",
        "description": "Caused by Xanthomonas bacteria. Creates water-soaked lesions that turn brown with yellow halos.",
        "treatment": ["Apply copper bactericides", "Remove infected plant parts", "Avoid overhead watering", "Improve drainage"],
        "prevention": ["Use disease-free seeds", "Crop rotation (3+ years)", "Sanitize equipment"],
        "color": "#ef4444"
    },
    "Tomato___Early_blight": {
        "display": "Early Blight",
        "plant": "Tomato",
        "severity": "Moderate",
        "description": "Caused by Alternaria solani. Produces dark concentric rings (target-board pattern) on older leaves.",
        "treatment": ["Apply chlorothalonil or mancozeb", "Remove lower infected leaves", "Stake plants for airflow"],
        "prevention": ["Mulch around plants", "Water at base", "Rotate crops annually"],
        "color": "#f59e0b"
    },
    "Tomato___Late_blight": {
        "display": "Late Blight",
        "plant": "Tomato",
        "severity": "Critical",
        "description": "Caused by Phytophthora infestans (same pathogen as Irish potato famine). Rapidly destroys foliage.",
        "treatment": ["Apply metalaxyl + mancozeb immediately", "Remove and destroy infected plants", "Emergency fungicide program"],
        "prevention": ["Plant resistant varieties", "Avoid wet foliage", "Monitor weather forecasts"],
        "color": "#dc2626"
    },
    "Tomato___healthy": {
        "display": "Healthy",
        "plant": "Tomato",
        "severity": "None",
        "description": "The tomato plant is in excellent health with no visible disease symptoms.",
        "treatment": ["No treatment needed"],
        "prevention": ["Continue monitoring", "Balanced fertilization", "Proper spacing for airflow"],
        "color": "#22c55e"
    },
    "Corn_(maize)___Common_rust": {
        "display": "Common Rust",
        "plant": "Corn",
        "severity": "Moderate",
        "description": "Caused by Puccinia sorghi. Small, circular to elongated brown pustules appear on both leaf surfaces.",
        "treatment": ["Apply triazole fungicides", "Apply at early detection", "Scout fields regularly"],
        "prevention": ["Plant resistant hybrids", "Early planting dates", "Monitor crop regularly"],
        "color": "#f59e0b"
    },
    "Corn_(maize)___healthy": {
        "display": "Healthy",
        "plant": "Corn",
        "severity": "None",
        "description": "Corn plant is healthy and disease-free. Optimal growing conditions maintained.",
        "treatment": ["No treatment needed"],
        "prevention": ["Maintain soil health", "Proper spacing", "Adequate fertilization"],
        "color": "#22c55e"
    },
    "Potato___Early_blight": {
        "display": "Early Blight",
        "plant": "Potato",
        "severity": "Moderate",
        "description": "Alternaria solani causes dark, concentric-ringed lesions on older leaves, reducing photosynthesis.",
        "treatment": ["Apply chlorothalonil or azoxystrobin", "Remove infected foliage", "Improve plant nutrition"],
        "prevention": ["Crop rotation", "Avoid excessive nitrogen", "Use certified seed potatoes"],
        "color": "#f59e0b"
    },
    "Potato___Late_blight": {
        "display": "Late Blight",
        "plant": "Potato",
        "severity": "Critical",
        "description": "Phytophthora infestans — the most destructive potato disease globally. Spreads rapidly in cool, moist conditions.",
        "treatment": ["Apply metalaxyl-based fungicides immediately", "Destroy infected plants", "Harvest early if necessary"],
        "prevention": ["Use resistant varieties", "Avoid dense planting", "Monitor weather alerts"],
        "color": "#dc2626"
    },
    "Grape___Black_rot": {
        "display": "Black Rot",
        "plant": "Grape",
        "severity": "High",
        "description": "Guignardia bidwellii causes circular tan leaf lesions with dark borders and mummified berries.",
        "treatment": ["Apply myclobutanil or mancozeb", "Remove mummified berries and infected canes", "Improve canopy management"],
        "prevention": ["Prune for air circulation", "Apply fungicides at bud break", "Remove all infected material"],
        "color": "#ef4444"
    },
    "Grape___healthy": {
        "display": "Healthy",
        "plant": "Grape",
        "severity": "None",
        "description": "Grapevine is healthy with vibrant foliage and no disease symptoms present.",
        "treatment": ["No treatment needed"],
        "prevention": ["Regular canopy management", "Monitor for early symptoms", "Balanced nutrition program"],
        "color": "#22c55e"
    }
}

CLASSES = list(DISEASE_INFO.keys())

def simulate_prediction(image_data):
    """
    Simulates model prediction for demo purposes.
    In production, replace with actual TensorFlow/Keras model inference.
    """
    # Seed based on image data for consistent results
    seed = sum(image_data[:100]) if len(image_data) > 100 else 42
    rng = random.Random(seed)
    
    # Pick a primary class
    primary_idx = rng.randint(0, len(CLASSES) - 1)
    primary_class = CLASSES[primary_idx]
    primary_conf = rng.uniform(0.72, 0.97)
    
    # Generate top-5 predictions
    remaining = [c for c in CLASSES if c != primary_class]
    rng.shuffle(remaining)
    top5 = [(primary_class, primary_conf)]
    
    remaining_prob = 1.0 - primary_conf
    for i, cls in enumerate(remaining[:4]):
        if i == 3:
            conf = remaining_prob
        else:
            conf = rng.uniform(0.01, remaining_prob * 0.6)
            remaining_prob -= conf
        top5.append((cls, round(conf, 4)))
    
    top5.sort(key=lambda x: x[1], reverse=True)
    
    return {
        "class": primary_class,
        "confidence": round(primary_conf, 4),
        "top_predictions": [
            {"class": cls, "confidence": round(conf * 100, 2), "display": DISEASE_INFO[cls]["display"]}
            for cls, conf in top5
        ]
    }


def load_model():
    """Load TensorFlow model - production implementation"""
    try:
        import tensorflow as tf
        model_path = os.path.join(os.path.dirname(__file__), 'model', 'plant_disease_model.h5')
        if os.path.exists(model_path):
            model = tf.keras.models.load_model(model_path)
            return model
    except ImportError:
        pass
    return None


def preprocess_image(image_bytes):
    """Preprocess image for model inference"""
    try:
        import tensorflow as tf
        img = tf.keras.preprocessing.image.load_img(
            io.BytesIO(image_bytes), target_size=(224, 224)
        )
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0)
        img_array = img_array / 255.0
        return img_array
    except Exception:
        return None


MODEL = load_model()

# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        allowed = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}
        ext = file.filename.rsplit('.', 1)[-1].lower() if '.' in file.filename else ''
        if ext not in allowed:
            return jsonify({'error': f'Invalid file type. Allowed: {", ".join(allowed)}'}), 400

        image_bytes = file.read()

        # Use real model if available, else simulate
        if MODEL is not None:
            img_array = preprocess_image(image_bytes)
            if img_array is not None:
                predictions = MODEL.predict(img_array)
                predicted_idx = np.argmax(predictions[0])
                confidence = float(predictions[0][predicted_idx])
                predicted_class = CLASSES[predicted_idx] if predicted_idx < len(CLASSES) else CLASSES[0]
                
                top5_idx = np.argsort(predictions[0])[::-1][:5]
                top5 = [
                    {
                        "class": CLASSES[i] if i < len(CLASSES) else CLASSES[0],
                        "confidence": round(float(predictions[0][i]) * 100, 2),
                        "display": DISEASE_INFO.get(CLASSES[i] if i < len(CLASSES) else CLASSES[0], {}).get("display", "Unknown")
                    }
                    for i in top5_idx
                ]
                
                result = {
                    "class": predicted_class,
                    "confidence": round(confidence, 4),
                    "top_predictions": top5
                }
            else:
                result = simulate_prediction(image_bytes)
        else:
            # Simulate inference time
            time.sleep(1.2)
            result = simulate_prediction(image_bytes)

        # Enrich with disease info
        disease_key = result['class']
        disease_data = DISEASE_INFO.get(disease_key, DISEASE_INFO["Tomato___healthy"])

        response = {
            "success": True,
            "prediction": {
                "class_key": disease_key,
                "display_name": disease_data["display"],
                "plant": disease_data["plant"],
                "confidence": round(result["confidence"] * 100, 2),
                "severity": disease_data["severity"],
                "description": disease_data["description"],
                "treatment": disease_data["treatment"],
                "prevention": disease_data["prevention"],
                "accent_color": disease_data["color"],
                "is_healthy": disease_data["severity"] == "None",
                "top_predictions": result["top_predictions"]
            }
        }

        return jsonify(response)

    except Exception as e:
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500


@app.route('/api/diseases', methods=['GET'])
def get_diseases():
    """Return all supported disease classes"""
    diseases = []
    for key, info in DISEASE_INFO.items():
        diseases.append({
            "key": key,
            "display": info["display"],
            "plant": info["plant"],
            "severity": info["severity"],
            "color": info["color"]
        })
    return jsonify({"diseases": diseases, "total": len(diseases)})


@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "online",
        "model_loaded": MODEL is not None,
        "supported_classes": len(CLASSES),
        "version": "2.0.0"
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
