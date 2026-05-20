import cv2
import threading
import queue
import json
import os
import dlib
from detector import EyeDetector
from alarm_controller import AlarmController

# Load Configuration
config_path = os.path.join(os.path.dirname(__file__), 'settings.json')
with open(config_path, 'r') as f:
    config = json.load(f)

roi_queue = queue.Queue(maxsize=1)
result_queue = queue.Queue(maxsize=1)

def inference_worker():
    detector = EyeDetector()
    while True:
        frame, roi = roi_queue.get()
        result = detector.detect_drowsiness(frame, roi)
        if not result_queue.full():
            result_queue.put(result)

def main():
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    
    # Initialize detector for recovery
    dlib_detector = dlib.get_frontal_face_detector()
    
    def get_initial_roi(frame):
        roi = cv2.selectROI("Select ROI", frame, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow("Select ROI")
        return roi

    roi = get_initial_roi(frame)
    tracker = cv2.legacy.TrackerCSRT_create()
    tracker.init(frame, roi)
    
    alarm = AlarmController()
    threading.Thread(target=inference_worker, daemon=True).start()
    
    drowsy_counter = 0
    no_face_counter = 0
    tracking_failure_count = 0

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        success, roi = tracker.update(frame)
        
        if success:
            tracking_failure_count = 0
            x, y, w, h = tuple(map(int, roi))
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 3)
            
            if roi_queue.empty():
                roi_queue.put((frame.copy(), roi))
                
            if not result_queue.empty():
                res = result_queue.get()
                if res == "DROWSY":
                    drowsy_counter += 1
                    if drowsy_counter >= config['consecutive_frames_alarm']: alarm.play()
                else:
                    drowsy_counter = 0
                    alarm.stop()
        else:
            tracking_failure_count += 1
            cv2.putText(frame, f"Tracking Failure: {tracking_failure_count}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            if tracking_failure_count >= config['max_tracking_failure_frames']:
                # Recovery mechanism
                faces = dlib_detector(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                if len(faces) > 0:
                    x, y, w, h = faces[0].left(), faces[0].top(), faces[0].width(), faces[0].height()
                    roi = (x, y, w, h)
                    tracker = cv2.legacy.TrackerCSRT_create()
                    tracker.init(frame, roi)
                    tracking_failure_count = 0
        
        cv2.imshow("Drowsiness Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
