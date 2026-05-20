import cv2
import threading
import queue
from detector import EyeDetector
from alarm_controller import AlarmController

# Configuration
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
    roi = cv2.selectROI("Select ROI", frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Select ROI")
    
    # Using cv2.legacy tracker as per original code
    tracker = cv2.legacy.TrackerCSRT_create()
    tracker.init(frame, roi)
    
    alarm = AlarmController()
    threading.Thread(target=inference_worker, daemon=True).start()
    
    drowsy_counter = 0
    no_face_counter = 0

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        success, roi = tracker.update(frame)
        if success:
            x, y, w, h = tuple(map(int, roi))
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 3)
            
            if roi_queue.empty():
                roi_queue.put((frame.copy(), roi))
                
            if not result_queue.empty():
                res = result_queue.get()
                if res == "DROWSY":
                    drowsy_counter += 1
                    no_face_counter = 0
                    if drowsy_counter >= 3: alarm.play()
                elif res == "NO_FACE":
                    no_face_counter += 1
                    if no_face_counter >= 3: alarm.play()
                else:
                    drowsy_counter = 0
                    no_face_counter = 0
                    alarm.stop()
        
        cv2.imshow("Drowsiness Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
