import cv2
import numpy as np
import tensorflow as tf
import dlib

class EyeDetector:
    def __init__(self, model_path='drowziness_model2.h5', predictor_path="shape_predictor_68_face_landmarks.dat"):
        self.model = tf.keras.models.load_model(model_path)
        self.detector = dlib.get_frontal_face_detector()
        # Note: predictor variable was unused in logic but kept for structural completeness
        # self.predictor = dlib.shape_predictor(predictor_path)

    def detect_drowsiness(self, frame, roi):
        a, b, wid, height = tuple(map(int, roi))
        mask = frame[b:b+height, a:a+wid]
        if mask.size == 0:
            return "NO_MASK"
        
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        faces = self.detector(mask)
        
        if len(faces) == 0:
            return "NO_FACE"
        
        mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
        mask = mask / 255.0
        mask = cv2.resize(mask, (64, 64))
        mask = np.expand_dims(mask, axis=0)
        
        prediction = self.model.predict(mask, verbose=0)
        return "DROWSY" if prediction[0][0] < 0.25 else "AWAKE"
