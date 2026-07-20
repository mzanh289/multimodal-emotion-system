import numpy as np
import librosa
import soundfile as sf
import os


def handle_sample_rate(y, sr, target_sr=16000):
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    return y


def handle_silent(y, top_db=25):
    y, _ = librosa.effects.trim(y, top_db=top_db)
    return y


def normalize_audio(y):
    return librosa.util.normalize(y)


def extract_audio_features(audio_array,
                           sample_rate,
                           mfcc=True,
                           chroma=True,
                           mel=True,
                           contrast=True,
                           tonnetz=True,
                           target_sample_rate=16000):
    try:
        y = np.asarray(audio_array, dtype=np.float32)
        if y.ndim > 1:
            y = librosa.to_mono(y)

        # Preprocessing steps
        y = handle_sample_rate(y, sample_rate, target_sample_rate)
        y = handle_silent(y, top_db=25)
        if len(y) == 0:
            return np.zeros(422)

        y = normalize_audio(y)
        
        features = []
        
        # STFT for spectral features
        stft = np.abs(librosa.stft(y))
        
        # MFCC + DELTA + DELTA2
        if mfcc:
            mfccs = librosa.feature.mfcc(y=y, sr=target_sample_rate, n_mfcc=40)
            delta = librosa.feature.delta(mfccs)
            delta2 = librosa.feature.delta(mfccs, order=2)
            
            for feat in (mfccs, delta, delta2):
                features.append(np.mean(feat, axis=1))
                features.append(np.std(feat, axis=1))
        
        # CHROMA
        if chroma:
            chroma_feat = librosa.feature.chroma_stft(S=stft, sr=target_sample_rate)
            features.append(np.mean(chroma_feat, axis=1))
            features.append(np.std(chroma_feat, axis=1))

        # MEL-SPECTROGRAM
        if mel:
            mel_feat = librosa.feature.melspectrogram(y=y, sr=target_sample_rate, n_mels=64)
            mel_feat = librosa.power_to_db(mel_feat)
            features.append(np.mean(mel_feat, axis=1))
            features.append(np.std(mel_feat, axis=1))

        # SPECTRAL CONTRAST
        if contrast:
            contrast_feat = librosa.feature.spectral_contrast(S=stft, sr=target_sample_rate)
            features.append(np.mean(contrast_feat, axis=1))
            features.append(np.std(contrast_feat, axis=1))

        # TONNETZ
        if tonnetz:
            harmonic = librosa.effects.harmonic(y)
            tonnetz_feat = librosa.feature.tonnetz(y=harmonic, sr=target_sample_rate)
            features.append(np.mean(tonnetz_feat, axis=1))
            features.append(np.std(tonnetz_feat, axis=1))
        
        # ENERGY FEATURES
        rms = librosa.feature.rms(y=y)
        zcr = librosa.feature.zero_crossing_rate(y)
        
        features.append([np.mean(rms), np.std(rms)])
        features.append([np.mean(zcr), np.std(zcr)])
        
        # Concatenate all features
        feature_vector = np.hstack(features)

        return feature_vector
        
    except Exception as e:
        print(f" Error extracting audio features: {e}")
        import traceback
        traceback.print_exc()
        return np.zeros(422)


def extract_audio_features_from_file(video_path,
                                    mfcc=True,
                                    chroma=True,
                                    mel=True,
                                    contrast=True,
                                    tonnetz=True,
                                    sample_rate=16000):
    try:
        y, sr = librosa.load(video_path, sr=None, mono=True)
        return extract_audio_features(
            audio_array=y,
            sample_rate=sr,
            mfcc=mfcc,
            chroma=chroma,
            mel=mel,
            contrast=contrast,
            tonnetz=tonnetz,
            target_sample_rate=sample_rate
        )
    except Exception as e:
        print(f" Error extracting audio features from file: {e}")
        import traceback
        traceback.print_exc()
        return np.zeros(422)

