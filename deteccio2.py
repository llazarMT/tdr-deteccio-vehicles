import cv2
import csv
import time
from datetime import datetime
from ultralytics import YOLO

# 1. PREPARAR L'ARXIU EXCEL (CSV)
# Creem (o sobreescrivim) l'arxiu i hi afegim la capçalera (les columnes)
arxiu_csv = open('registre_vehicles.csv', mode='w', newline='', encoding='utf-8')
escriptor = csv.writer(arxiu_csv)
escriptor.writerow(["Hora", "ID_Vehicle", "Classe", "Total_Acumulat"])

# 2. INICIAR EL MODEL I EL VÍDEO
model = YOLO("runs/detect/TDR_Entrenamiento/yolov8_kitti_medium_scratch/weights/best.pt")
cap = cv2.VideoCapture("videos\\videocamera5_backwards.mp4")

# Obtenir els FPS originals del vídeo per sincronitzar el temps real
fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    fps = 30.0

historial_y = {}
vehicles_comptats = []
total_vehicles = 0

inici_video = time.perf_counter()
num_frame = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break 
    num_frame += 1

    # Redimensionar proporcionalment vídeos Full HD/4K a 960 px d'amplada per mantenir >30 FPS reals
    # (YOLOv8 ja redimensiona internament a 640 px, així que no es perd precisió)
    if frame.shape[1] > 960:
        nova_alcada = int(frame.shape[0] * (960 / frame.shape[1]))
        frame = cv2.resize(frame, (960, nova_alcada))
        
    amplada = frame.shape[1]
    y_linea = int(frame.shape[0] / 2)
    
    resultats = model.track(frame, persist=True, verbose=False)
    frame = resultats[0].plot() 
    
    cv2.line(frame, (0, y_linea), (amplada, y_linea), (0, 0, 255), 3)
    
    capses = resultats[0].boxes
    for capsa in capses:
        if capsa.id is not None:
            id_cotxe = int(capsa.id[0])
            
            # Saber quina classe és (Coche, Camió, etc.)
            id_classe = int(capsa.cls[0])
            nom_classe = model.names[id_classe]
            
            # Calcular el centre
            y1 = int(capsa.xyxy[0][1])
            y2 = int(capsa.xyxy[0][3])
            centre_y = int((y1 + y2) / 2)
            
            if id_cotxe in historial_y:
                posicio_anterior = historial_y[id_cotxe]
                
                creua_cap_abaix = posicio_anterior < y_linea and centre_y >= y_linea
                creua_cap_adalt = posicio_anterior > y_linea and centre_y <= y_linea
                
                if (creua_cap_abaix or creua_cap_adalt):
                    if id_cotxe not in vehicles_comptats:
                        vehicles_comptats.append(id_cotxe)
                        total_vehicles = total_vehicles + 1
                        
                        # --- GUARDAR AL CSV (EXCEL) ---
                        hora_actual = datetime.now().strftime("%H:%M:%S")
                        escriptor.writerow([hora_actual, id_cotxe, nom_classe, total_vehicles])
                        
            historial_y[id_cotxe] = centre_y
            
    cv2.putText(frame, f"Vehicles Totals: {total_vehicles}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    cv2.imshow('Deteccio TDR', frame)
    
    # cv2.pollKey() refresca la finestra i llegeix el teclat sense la pausa de ~15 ms de waitKey a Windows
    if cv2.pollKey() == ord('q'):
        break

    # Sincronitzar amb el rellotge absolut del vídeo per evitar l'acumulació de retard de Windows
    temps_objectiu = inici_video + (num_frame / fps)
    while time.perf_counter() < temps_objectiu:
        pass

# Tancar i guardar-ho tot de forma segura
cap.release()
cv2.destroyAllWindows()
arxiu_csv.close()
print("S'han guardat totes les dades a l'arxiu 'registre_vehicles.csv'")
