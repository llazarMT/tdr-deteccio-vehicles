from ultralytics import YOLO

def main():
    
    # ---------------------------------------------------------
    # 1. ENTRENAMIENT DESDE ZERO AMB EL MODEL YOLOv8 Medium 
    # ---------------------------------------------------------

    print("Iniciant el programa d'entrenament...")
    model = YOLO('yolov8m.yaml') #yolov8m.yaml es la arquitectura Medium de YOLOv8, amb 25 millones de neuronas.
    
    # ---------------------------------------------------------
    # 2. DEFINICIO DE PARÀMETRES D'ENTRENAMENT
    # ---------------------------------------------------------

    print("Iniciant el entrenament.")
    results = model.train(
        data='kitti.yaml',       
        epochs=400,              
        patience=100,           
        imgsz=640,               
        batch=16,                
        device=0,                
        workers=4,               
        project='TDR_Entrenamiento', 
        name='yolov8_kitti_medium_scratch', 
        save=True,               
        plots=True,              
        cache=True               
    )
    
    print("\n¡Entrenament Finalitzat!")

if __name__ == '__main__':
    main()
