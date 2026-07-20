from flask import Flask, request, render_template, redirect, url_for, jsonify
import os
import tempfile
import pickle
import io
import base64
import cv2
import soundfile as sf
import librosa
from datetime import datetime
from collections import deque
import numpy as np
from werkzeug.utils import secure_filename
from model.loader import load_models
from pipelines.audio_pipeline import extract_audio_features, extract_audio_features_from_file
from pipelines.video_pipeline import extract_video_features, extract_video_features_from_file

# Sliding frame buffer for real-time video frames (maximum 8 frames)
FRAME_BUFFER = deque(maxlen=8)



import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

class WeightedEnsembleModel(BaseEstimator,  ClassifierMixin):
    def __init__(self, models=None, weights=None, classes=None):
        self.models = models
        self.weights = weights
        self.classes_ = classes  

    def fit(self, X=None, y=None):

        if self.classes_ is None:
            if hasattr(self.models[0], "classes_"):
                self.classes_ = self.models[0].classes_
            else:
                self.classes_ = np.arange(
                    self.models[0].predict_proba(X).shape[1]
                )
        return self

    def predict_proba(self, X):
        if not hasattr(self, "classes_"):
            raise AttributeError("WeightedEnsembleModel has no attribute 'classes_'")

        probs = np.zeros((X.shape[0], len(self.classes_)))

        for model, w in zip(self.models, self.weights):

            if hasattr(model, "predict_proba"):
                p = model.predict_proba(X)

            elif hasattr(model, "decision_function"):
                scores = model.decision_function(X)

                # Softmax để chuyển score -> xác suất
                scores = np.atleast_2d(scores)
                scores = scores - np.max(scores, axis=1, keepdims=True)
                exp = np.exp(scores)
                p = exp / np.sum(exp, axis=1, keepdims=True)

            else:
                pred = model.predict(X)
                p = np.zeros((X.shape[0], len(self.classes_)))
                p[np.arange(X.shape[0]), pred.astype(int)] = 1

            probs += w * p

        row_sums = probs.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        probs = probs / row_sums

        return probs


    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]

    def __setstate__(self, state):
        self.__dict__.update(state)

        if not hasattr(self, "classes_") or self.classes_ is None:
            if self.models and hasattr(self.models[0], "classes_"):
                self.classes_ = self.models[0].classes_
            else:
                # fallback an toàn
                self.classes_ = np.arange(
                    self.models[0].predict_proba(
                        np.zeros((1, self.models[0].n_features_in_))
                    ).shape[1]
                )




UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}


try:
    audio_components, video_components = load_models()
    print(" Models loaded successfully!")
    print("Sub models:")
    for i, m in enumerate(video_components["model"].models):
        print(i, type(m))
    
    if isinstance(video_components['model'], WeightedEnsembleModel):
        if not hasattr(video_components['model'], "classes_") or video_components['model'].classes_ is None:
            print(" Initializing classes_ for WeightedEnsembleModel...")
            dummy_X = np.zeros((1, video_components['model'].models[0].n_features_in_))
            video_components['model'].fit(dummy_X)
            print(" classes_ initialized successfully!")
    
except Exception as e:
    print(f" Error loading models: {e}")
    print("Running in demo mode with mock data")
    audio_components = None
    video_components = None


def ensemble_predictions(audio_prob, video_prob, weights=(0.5, 0.5)):
    labels = sorted(set(list(audio_prob.keys()) + list(video_prob.keys())))
    wa, wv = weights
    combined = {l: wa * audio_prob.get(l, 0.0) + wv * video_prob.get(l, 0.0) for l in labels}
    final = max(combined.items(), key=lambda x: x[1])[0]
    return final


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files.get('file')
        if not file:
            return redirect(request.url)
        
        filename = secure_filename(file.filename)
        fp = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        try:
            file.save(fp)
            
            if audio_components is None or video_components is None:
                audio_labels = {'happy': 0.65, 'sad': 0.15, 'angry': 0.10, 'neutral': 0.10}
                video_labels = {'happy': 0.55, 'sad': 0.20, 'angry': 0.15, 'neutral': 0.10}
                audio_pred = 'happy'
                video_pred = 'happy'
            else:
                print(" Extracting audio features")
                audio_feat = extract_audio_features_from_file(fp)
                
                print(" Extracting video features")
                video_feat = extract_video_features_from_file(fp)
                
                # AUDIO PREDICTION
                X_audio = audio_feat.reshape(1, -1)
                X_audio_scaled = audio_components['scaler'].transform(X_audio)
                
                # Predict
                y_audio_pred = audio_components['model'].predict(X_audio_scaled)
                audio_pred = audio_components['encoder'].inverse_transform(y_audio_pred)[0]
                
                # Get probabilities
                if hasattr(audio_components['model'], 'predict_proba'):
                    audio_probs = audio_components['model'].predict_proba(X_audio_scaled)[0]
                    audio_labels = {
                        cls: float(prob) 
                        for cls, prob in zip(audio_components['encoder'].classes_, audio_probs)
                    }
                else:
                    audio_labels = {audio_pred: 1.0}

                # VIDEO PREDICTION
                X_video = video_feat.reshape(1, -1)
                X_video_scaled = video_components['scaler'].transform(X_video)
                X_video_pca = video_components['pca'].transform(X_video_scaled)
                X_video_selected = video_components['selector'].transform(X_video_pca)
                
                # Predict
                y_video_pred = video_components['model'].predict(X_video_selected)[0]
                video_pred = EMOTION_MAP.get(f"{y_video_pred+1:02d}", "unknown")
                
                # Get probabilities
                if hasattr(video_components['model'], 'predict_proba'):
                    video_probs = video_components['model'].predict_proba(X_video_selected)[0]
                    video_labels = {
                        EMOTION_MAP.get(f"{i+1:02d}", f"class_{i}"): float(prob)
                        for i, prob in enumerate(video_probs)
                    }
            # Normalize dictionaries to guarantee sum = 1.0
            total_a = sum(audio_labels.values())
            if total_a > 0:
                audio_labels = {k: v / total_a for k, v in audio_labels.items()}
            total_v = sum(video_labels.values())
            if total_v > 0:
                video_labels = {k: v / total_v for k, v in video_labels.items()}

            # Apply ensemble method (weighted average only)
            final_prediction = ensemble_predictions(audio_labels, video_labels, weights=(0.5, 0.5))


            
            return render_template(
                'index.html',
                audio=audio_labels,
                video=video_labels,
                audio_pred=audio_pred,
                video_pred=video_pred,
                final_prediction=final_prediction,
                error=None
            )
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return render_template(
                'index.html',
                error=f"Error processing video: {str(e)}"
            )
        finally:
            if os.path.exists(fp):
                try:
                    os.remove(fp)
                except:
                    pass
    
    return render_template('index.html')


@app.route('/realtime')
def realtime():
    return render_template('realtime.html')


@app.route('/api/reset_stream', methods=['POST'])

def reset_stream():
    global FRAME_BUFFER
    FRAME_BUFFER.clear()
    return jsonify({"status": "success", "message": "Frame buffer reset"})


@app.route('/api/predict_realtime', methods=['POST'])
def predict_realtime():

    try:
        timestamp_str = datetime.now().isoformat()
        
        # 1. Decode Image Frame
        frame = None
        if 'frame' in request.files:
            file_bytes = request.files['frame'].read()
            nparr = np.frombuffer(file_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        elif 'image' in request.files:
            file_bytes = request.files['image'].read()
            nparr = np.frombuffer(file_bytes, np.uint8)
        elif 'image' in request.form:
            img_data = request.form['image']
            if ',' in img_data:
                img_data = img_data.split(',')[1]
            file_bytes = base64.b64decode(img_data)
            nparr = np.frombuffer(file_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        elif request.is_json and 'image' in request.json:
            img_data = request.json['image']
            if ',' in img_data:
                img_data = img_data.split(',')[1]
            file_bytes = base64.b64decode(img_data)
            nparr = np.frombuffer(file_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
        if frame is not None:
            FRAME_BUFFER.append(frame)
            
        # 2. Decode Audio Chunk
        audio_array, sample_rate = None, 16000
        audio_bytes = None
        if 'audio' in request.files:
            audio_bytes = request.files['audio'].read()
            print(f"\n[REALTIME AUDIO STAGE 3: DECODE] Received audio file via request.files ({len(audio_bytes)} bytes)")
        elif request.is_json and 'audio' in request.json:
            audio_data = request.json['audio']
            if ',' in audio_data:
                audio_data = audio_data.split(',')[1]
            audio_bytes = base64.b64decode(audio_data)
            print(f"\n[REALTIME AUDIO STAGE 3: DECODE] Received audio file via request.json ({len(audio_bytes)} bytes)")
        elif 'audio' in request.form:
            audio_data = request.form['audio']
            if ',' in audio_data:
                audio_data = audio_data.split(',')[1]
            audio_bytes = base64.b64decode(audio_data)
            print(f"\n[REALTIME AUDIO STAGE 3: DECODE] Received audio file via request.form ({len(audio_bytes)} bytes)")
        else:
            print("\n[REALTIME AUDIO STAGE 3: DECODE] No audio field in incoming request")

        if audio_bytes and len(audio_bytes) > 0:
            try:
                audio_array, sample_rate = sf.read(io.BytesIO(audio_bytes))
                if audio_array.ndim > 1:
                    audio_array = np.mean(audio_array, axis=1)
                print(f"[REALTIME AUDIO STAGE 3: DECODE SUCCESS] soundfile decoded audio_array: shape={audio_array.shape}, sr={sample_rate}")
            except Exception as sf_err:
                try:
                    audio_array, sample_rate = librosa.load(io.BytesIO(audio_bytes), sr=None, mono=True)
                    print(f"[REALTIME AUDIO STAGE 3: DECODE SUCCESS] librosa decoded audio_array: shape={audio_array.shape}, sr={sample_rate}")
                except Exception as lib_err:
                    print(f"[REALTIME AUDIO STAGE 3: DECODE ERROR] Failed to decode audio bytes! sf_err: {sf_err}, lib_err: {lib_err}")
                    audio_array = None

        # 3. Audio Feature Extraction & Audio Model Prediction
        audio_pred = 'unknown'
        audio_labels = {}
        if audio_array is not None and len(audio_array) > 0:
            print(f"[REALTIME AUDIO STAGE 4: FEATURE EXTRACTION] Passing audio_array ({len(audio_array)} samples) to extract_audio_features()")
            audio_feat = extract_audio_features(audio_array, sample_rate)
            print(f"[REALTIME AUDIO STAGE 4: FEATURE EXTRACTION SUCCESS] Feature vector shape: {audio_feat.shape}, min: {audio_feat.min():.4f}, max: {audio_feat.max():.4f}")
            if audio_components is not None:
                X_audio = audio_feat.reshape(1, -1)
                X_audio_scaled = audio_components['scaler'].transform(X_audio)
                y_audio_pred = audio_components['model'].predict(X_audio_scaled)
                audio_pred = audio_components['encoder'].inverse_transform(y_audio_pred)[0]
                
                if hasattr(audio_components['model'], 'predict_proba'):
                    audio_probs = audio_components['model'].predict_proba(X_audio_scaled)[0]
                    audio_labels = {
                        cls: float(prob)
                        for cls, prob in zip(audio_components['encoder'].classes_, audio_probs)
                    }
                else:
                    audio_labels = {audio_pred: 1.0}
                print(f"[REALTIME AUDIO STAGE 5: PREDICTION SUCCESS] Audio Prediction: '{audio_pred}', probabilities: {audio_labels}")
        else:
            print("[REALTIME AUDIO STAGE 4 & 5: SKIPPED] No audio_array available for feature extraction & prediction.")


        # 4. Check Rolling Frame Buffer Readiness (Require exactly 8 consecutive frames)
        if len(FRAME_BUFFER) < 8:
            return jsonify({
                "timestamp": timestamp_str,
                "status": "buffering",
                "buffer_count": len(FRAME_BUFFER),
                "audio_prediction": audio_pred if audio_pred != 'unknown' else "buffering...",
                "video_prediction": f"Buffering ({len(FRAME_BUFFER)}/8)",
                "ensemble_prediction": "Buffering...",
                "audio_probabilities": audio_labels,
                "video_probabilities": {}
            })

        # 5. Video Feature Extraction on 8 Unique Consecutive Frames
        video_feat = extract_video_features(list(FRAME_BUFFER))

        # 6. Perform Video Inference
        if video_components is None:
            video_labels = {'happy': 0.55, 'sad': 0.20, 'angry': 0.15, 'neutral': 0.10}
            video_pred = 'happy'
        else:
            X_video = video_feat.reshape(1, -1)
            X_video_scaled = video_components['scaler'].transform(X_video)
            X_video_pca = video_components['pca'].transform(X_video_scaled)
            X_video_selected = video_components['selector'].transform(X_video_pca)
            
            y_video_pred = video_components['model'].predict(X_video_selected)[0]
            video_pred = EMOTION_MAP.get(f"{y_video_pred+1:02d}", "unknown")
            
            if hasattr(video_components['model'], 'predict_proba'):
                video_probs = video_components['model'].predict_proba(X_video_selected)[0]
                video_labels = {
                    EMOTION_MAP.get(f"{i+1:02d}", f"class_{i}"): float(prob)
                    for i, prob in enumerate(video_probs)
                }
            else:
                video_labels = {video_pred: 1.0}

        # 7. Normalize Dictionaries to Guarantee Probability Sum = 1.0
        total_a = sum(audio_labels.values())
        if total_a > 0:
            audio_labels = {k: v / total_a for k, v in audio_labels.items()}
        total_v = sum(video_labels.values())
        if total_v > 0:
            video_labels = {k: v / total_v for k, v in video_labels.items()}

        final_prediction = ensemble_predictions(audio_labels, video_labels, weights=(0.5, 0.5))

        return jsonify({
            "timestamp": timestamp_str,
            "status": "active",
            "buffer_count": 8,
            "audio_prediction": audio_pred,
            "video_prediction": video_pred,
            "ensemble_prediction": final_prediction,
            "audio_probabilities": audio_labels,
            "video_probabilities": video_labels
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            "error": f"Failed to process real-time frame: {str(e)}",
            "timestamp": datetime.now().isoformat()
        }), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)


