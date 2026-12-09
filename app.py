# backend/app.py
# Flask API pour la reconnaissance faciale

from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import io
import json
import base64
from pathlib import Path
import logging

# Configuration
app = Flask(__name__)
CORS(app)  # Permettre les requêtes depuis Angular



# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Charger le modèle et les noms de classes
MODEL_PATH = 'MODEL_PATH/face_recognition_vgg16_full.keras'
CLASS_NAMES_PATH = 'CLASS_NAMES_PATH/class_names.json'

try:
    model = keras.models.load_model(MODEL_PATH)
    logger.info("✓ Modèle chargé avec succès")
    
    with open(CLASS_NAMES_PATH, 'r', encoding='utf-8') as f:
        class_names = json.load(f)
    logger.info(f"✓ {len(class_names)} classes chargées")
    
except Exception as e:
    logger.error(f"Erreur lors du chargement: {e}")
    model = None
    class_names = {}

# Paramètres
IMG_SIZE = (224, 224)
TOP_K = 5

# ============================================================
# FONCTIONS UTILITAIRES
# ============================================================

def preprocess_image(image_data):
    """Prétraite une image pour la prédiction"""
    try:
        # Charger l'image
        if isinstance(image_data, bytes):
            image = Image.open(io.BytesIO(image_data))
        else:
            image = Image.open(image_data)
        
        # Convertir en RGB si nécessaire
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Redimensionner
        image = image.resize(IMG_SIZE)
        
        # Convertir en array et normaliser
        img_array = np.array(image, dtype=np.float32)
        img_array = img_array / 255.0
        
        # Ajouter dimension batch
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array, None
    
    except Exception as e:
        return None, str(e)

def get_top_predictions(predictions, k=5):
    """Retourne les k meilleures prédictions"""
    top_k_indices = np.argsort(predictions[0])[-k:][::-1]
    
    results = []
    for idx in top_k_indices:
        results.append({
            'celebrity': class_names.get(str(idx), f'Class {idx}'),
            'confidence': float(predictions[0][idx]),
            'percentage': round(float(predictions[0][idx]) * 100, 2)
        })
    
    return results

# ============================================================
# ROUTES API
# ============================================================

@app.route('/api/verification', methods=['GET'])
def health_check():
    """Vérification de l'état de l'API"""
    return jsonify({
        'status': 'correct',
        'model_loaded': model is not None,
        'num_classes': len(class_names)
    })

@app.route('/api/classes', methods=['GET'])
def get_classes():
    """Retourne la liste des célébrités reconnues"""
    celebrities = sorted([name for name in class_names.values()])
    return jsonify({
        'count': len(celebrities),
        'celebrities': celebrities
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Effectue une prédiction sur une image uploadée
    
    Request:
        - file: Image file (multipart/form-data)
        OU
        - image: Base64 encoded image (JSON)
    
    Response:
        {
            'success': bool,
            'predictions': [
                {
                    'celebrity': str,
                    'confidence': float,
                    'percentage': float
                }
            ],
            'top_prediction': {
                'celebrity': str,
                'confidence': float,
                'percentage': float
            }
        }
    """
    
    if model is None:
        return jsonify({
            'success': False,
            'error': 'Modèle non chargé'
        }), 500
    
    try:
        # Récupérer l'image
        if 'file' in request.files:
            # Upload de fichier
            file = request.files['file']
            if file.filename == '':
                return jsonify({
                    'success': False,
                    'error': 'Aucun fichier sélectionné'
                }), 400
            
            image_data = file.read()
        
        elif request.is_json and 'image' in request.json:
            # Image base64
            base64_image = request.json['image']
            if ',' in base64_image:
                base64_image = base64_image.split(',')[1]
            image_data = base64.b64decode(base64_image)
        
        else:
            return jsonify({
                'success': False,
                'error': 'Aucune image fournie'
            }), 400
        
        # Prétraiter l'image
        img_array, error = preprocess_image(image_data)
        if error:
            return jsonify({
                'success': False,
                'error': f'Erreur de prétraitement: {error}'
            }), 400
        
        # Prédiction
        predictions = model.predict(img_array, verbose=0)
        
        # Obtenir les top prédictions
        top_predictions = get_top_predictions(predictions, k=TOP_K)
        
        return jsonify({
            'success': True,
            'predictions': top_predictions,
            'top_prediction': top_predictions[0]
        })
    
    except Exception as e:
        logger.error(f"Erreur lors de la prédiction: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/manypredict', methods=['POST'])
def batch_predict():
    """
    Prédiction sur plusieurs images
    
    Request:
        - files: Multiple image files
    
    Response:
        {
            'success': bool,
            'results': [
                {
                    'filename': str,
                    'predictions': [...],
                    'top_prediction': {...}
                }
            ]
        }
    """
    
    if model is None:
        return jsonify({
            'success': False,
            'error': 'Modèle non chargé'
        }), 500
    
    try:
        files = request.files.getlist('files')
        
        if not files:
            return jsonify({
                'success': False,
                'error': 'Aucun fichier fourni'
            }), 400
        
        results = []
        
        for file in files:
            try:
                image_data = file.read()
                img_array, error = preprocess_image(image_data)
                
                if error:
                    results.append({
                        'filename': file.filename,
                        'success': False,
                        'error': error
                    })
                    continue
                
                predictions = model.predict(img_array, verbose=0)
                top_predictions = get_top_predictions(predictions, k=TOP_K)
                
                results.append({
                    'filename': file.filename,
                    'success': True,
                    'predictions': top_predictions,
                    'top_prediction': top_predictions[0]
                })
            
            except Exception as e:
                results.append({
                    'filename': file.filename,
                    'success': False,
                    'error': str(e)
                })
        
        return jsonify({
            'success': True,
            'results': results,
            'total': len(files),
            'successful': sum(1 for r in results if r.get('success', False))
        })
    
    except Exception as e:
        logger.error(f"Erreur lors de la prédiction batch: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Retourne les informations sur le modèle"""
    if model is None:
        return jsonify({
            'success': False,
            'error': 'Modèle non chargé'
        }), 500
    
    try:
        return jsonify({
            'success': True,
            'model': {
                'name': 'VGG16 Transfer Learning',
                'input_shape': list(model.input_shape[1:]),
                'output_shape': list(model.output_shape[1:]),
                'num_classes': len(class_names),
                'total_params': model.count_params()
            }
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

# ============================================================
# POINT D'ENTRÉE
# ============================================================

if __name__ == '__main__':
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True
    )