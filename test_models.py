"""
Test script to verify model loading and basic functionality
"""
import os
import sys

print("=" * 60)
print("MODEL LOADING TEST")
print("=" * 60)

# Test 1: Check directory structure
print("\n1️⃣ Checking directory structure...")
base_dir = os.path.dirname(__file__)
model_dir = os.path.join(base_dir, 'model')

required_files = {
    'Audio Model Files': [
        os.path.join(model_dir, 'model_audio', 'model.pkl'),
        os.path.join(model_dir, 'model_audio', 'feature_scaler.pkl'),
        os.path.join(model_dir, 'model_audio', 'emotion_encoder.pkl'),
    ],
    'Video Model Files': [
        os.path.join(model_dir, 'model_images', 'weighted_ensemble_model.pkl'),
        os.path.join(model_dir, 'model_images', 'scaler.pkl'),
        os.path.join(model_dir, 'model_images', 'pca.pkl'),
        os.path.join(model_dir, 'model_images', 'selector.pkl'),
    ]
}

all_exist = True
for category, files in required_files.items():
    print(f"\n   {category}:")
    for file_path in files:
        exists = os.path.exists(file_path)
        status = "✅" if exists else "❌"
        print(f"   {status} {os.path.basename(file_path)}")
        if not exists:
            all_exist = False
            print(f"      Missing: {file_path}")

if not all_exist:
    print("\n⚠️  Some model files are missing!")
    sys.exit(1)

print("\n✅ All required files exist!")

# Test 2: Try loading models
print("\n2️⃣ Loading models...")
try:
    from model.loader import load_models
    audio_components, video_components = load_models()
    print("✅ Models loaded successfully!")
    
    # Print model info
    print(f"\n   Audio Model:")
    print(f"   - Type: {type(audio_components['model']).__name__}")
    print(f"   - Scaler: {type(audio_components['scaler']).__name__}")
    print(f"   - Encoder classes: {audio_components['encoder'].classes_}")
    
    print(f"\n   Video Model:")
    print(f"   - Type: {type(video_components['model']).__name__}")
    print(f"   - Scaler: {type(video_components['scaler']).__name__}")
    print(f"   - PCA components: {video_components['pca'].n_components_}")
    
except Exception as e:
    print(f"❌ Error loading models: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 3: Check pipeline modules
print("\n3️⃣ Checking pipeline modules...")
try:
    from pipelines.audio_pipeline import extract_audio_features_from_file
    from pipelines.video_pipeline import extract_video_features_from_file
    print("✅ Pipeline modules imported successfully!")
except Exception as e:
    print(f"❌ Error importing pipelines: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("✅ ALL TESTS PASSED!")
print("=" * 60)
print("\nYou can now run: python app.py")
