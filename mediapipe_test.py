import cv2
import numpy as np
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

def calculate_angle_3d(a, b, c):
    """
    Üç nokta arasındaki açıyı 3D uzayda derece cinsinden hesaplar.
    a: Omuz (Shoulder)
    b: Dirsek (Elbow) - Köşe Noktası (Vertex)
    c: Bilek (Wrist)
    """
    ba = np.array([a.x - b.x, a.y - b.y, a.z - b.z])
    bc = np.array([c.x - b.x, c.y - b.y, c.z - b.z])

    
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    if norm_ba == 0 or norm_bc == 0:
        return 0.0

  
    cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc)

    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)

    angle = np.arccos(cosine_angle)
    return np.degrees(angle)

def evaluate_gcs_motor_posture(left_angle, right_angle, left_wrist_y, right_wrist_y, nose_y):
    """
    Dirsek açıları ve el bileği yüksekliklerine göre temel GCS Motor Durum Değerlendirmesi.
    (Note: Y koordinatında ekranın üstü 0.0, altı 1.0'dır. Y değerinin küçülmesi elin yukarı kalkması demektir.)
    """

    if left_wrist_y < nose_y or right_wrist_y < nose_y:
        return "M6/M5: Aktif Hareket / Uyarıcıya Yönelim"


    if left_angle > 155 and right_angle > 155:
        return "M2 RİSK: Anormal Ekstansiyon (Deserebre)"

    if left_angle < 60 and right_angle < 60:
        return "M3 RİSK: Anormal Fleksiyon (Dekortike)"

    return "Nötr / Normal Hareket Aralığı"



base_options = python.BaseOptions(model_asset_path='pose_landmarker_lite.task')
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE
)

detector = vision.PoseLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)

# MediaPipe Pose Landmark Endeksleri
# 11: Sol Omuz, 13: Sol Dirsek, 15: Sol Bilek
# 12: Sağ Omuz, 14: Sağ Dirsek, 16: Sağ Bilek
# 0: Burun (Referans Noktası)

print("--- GCS Motor Analiz Modülü Başlatıldı ---")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    start_time = time.perf_counter()
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    detection_result = detector.detect(mp_image)
    end_time = time.perf_counter()

    latency_ms = (end_time - start_time) * 1000
    fps = 1 / (end_time - start_time) if (end_time - start_time) > 0 else 0

    if detection_result.pose_landmarks:
        for landmarks in detection_result.pose_landmarks:
           
            nose = landmarks[0]
            l_shoulder, l_elbow, l_wrist = landmarks[11], landmarks[13], landmarks[15]
            r_shoulder, r_elbow, r_wrist = landmarks[12], landmarks[14], landmarks[16]

        
            left_elbow_angle = calculate_angle_3d(l_shoulder, l_elbow, l_wrist)
            right_elbow_angle = calculate_angle_3d(r_shoulder, r_elbow, r_wrist)

            motor_status = evaluate_gcs_motor_posture(
                left_elbow_angle, right_elbow_angle, 
                l_wrist.y, r_wrist.y, nose.y
            )

       
            h, w, _ = frame.shape
            
          
            cv2.putText(frame, f"L: {int(left_elbow_angle)} deg", 
                        (int(l_elbow.x * w), int(l_elbow.y * h)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            cv2.putText(frame, f"R: {int(right_elbow_angle)} deg", 
                        (int(r_elbow.x * w), int(r_elbow.y * h)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

         
            cv2.rectangle(frame, (0, h - 50), (w, h), (0, 0, 0), -1)
            cv2.putText(frame, f"GCS Motor Status: {motor_status}", (10, h - 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)


    cv2.putText(frame, f"FPS: {fps:.1f} | Latency: {latency_ms:.1f}ms", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("GCS Real-Time Motor Response Analyzer", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()