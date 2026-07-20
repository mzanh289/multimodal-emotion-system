import numpy as np
import cv2
from skimage.feature import hog
import os


def sample_frames(video_path, num_frames=8):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        return None
    
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None

    idxs = np.linspace(0, max(total - 1, 1), min(total, num_frames), dtype=int)
    frames = []
    
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (128, 128))
        frames.append(gray)
    
    cap.release()
    
    while len(frames) < num_frames:
        if len(frames) > 0:
            frames.append(frames[-1].copy())
        else:
            frames.append(np.zeros((128, 128), dtype=np.uint8))
    
    return np.array(frames)


def extract_hog(frame):
    return hog(
        frame, 
        orientations=9, 
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2), 
        block_norm="L2-Hys", 
        feature_vector=True
    )


def extract_optical_flow(f1, f2):
    flow = cv2.calcOpticalFlowFarneback(
        f1, f2, None, 
        pyr_scale=0.5, 
        levels=3, 
        winsize=15,
        iterations=3, 
        poly_n=5, 
        poly_sigma=1.2, 
        flags=0
    )
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    return np.array([np.mean(mag), np.std(mag), np.mean(ang), np.std(ang)])


def temporal_aggregation(features):
    if len(features) == 0:
        return np.array([])
    
    features = np.array(features)
    mean_f = np.mean(features, axis=0)
    std_f = np.std(features, axis=0)
    
    if len(features) > 1:
        delta = np.mean(np.abs(np.diff(features, axis=0)), axis=0)
    else:
        delta = np.zeros_like(mean_f)
    
    return np.concatenate([mean_f, std_f, delta])


def extract_video_features_from_file(video_path, num_frames=8):
    try:
        frames = sample_frames(video_path, num_frames)
        if frames is None or len(frames) == 0:
            print("Error: Could not read frames from video")
            return np.zeros(1000)  

        hog_feats = []
        for frame in frames:
            hog_feats.append(extract_hog(frame))

        flow_feats = []
        for i in range(len(frames) - 1):
            flow_feats.append(extract_optical_flow(frames[i], frames[i + 1]))
        
        hog_agg = temporal_aggregation(np.array(hog_feats))
        flow_agg = temporal_aggregation(np.array(flow_feats)) if len(flow_feats) > 0 else np.array([])
        
        if len(flow_agg) > 0:
            feature_vector = np.concatenate([hog_agg, flow_agg])
        else:
            feature_vector = hog_agg
        
        return feature_vector
        
    except Exception as e:
        print(f"Error extracting video features: {e}")
        return np.zeros(1000) 
