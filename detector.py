import cv2
import numpy as np
import tensorflow as tf
import dlib
import json
import os

class EyeDetector:
    def __init__(self, model_path='drowziness_model2.h5'):
        self.model = tf.keras.models.load_model(model_path)
        self.detector = dlib.get_frontal_face_detector()
        
        # Load config for threshold
        config_path = os.path.join(os.path.dirname(__file__), 'settings.json')
        with open(config_path, 'r') as f:
            self.config = json.load(f)

    def detect_drowsiness(self, frame, roi):
        a, b, wid, height = tuple(map(int, roi))
        mask = frame[b:b+height, a:a+wid]
        if mask.size == 0:
            return "NO_MASK"
        
        mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        faces = self.detector(mask_gray)
        
        if len(faces) == 0:
            return "NO_FACE"
        
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
        mask = mask / 255.0
        mask = cv2.resize(mask, (64, 64))
        mask = np.expand_dims(mask, axis=0)
        
        prediction = self.model.predict(mask, verbose=0)
        return "DROWSY" if prediction[0][0] < self.config['drowsiness_threshold'] else "AWAKE"
