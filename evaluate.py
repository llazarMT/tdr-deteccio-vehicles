from ultralytics import YOLO
import pandas as pd
import os

def main():
    # ---------------------------------------------------------
    # 1. Cargar el model YOLOv8 Medium entrenat.
    # ---------------------------------------------------------
   
    ruta_modelo = 'runs\\detect\\TDR_Entrenamiento\\yolov8_kitti_medium_scratch\\weights\\best.pt'
    
    if not os.path.exists(ruta_modelo):
        print(f"Error: No s'ha trobat el model en {ruta_modelo}.")
        return

    print(f" Model carregat de la ruta {ruta_modelo}")
    model = YOLO(ruta_modelo)
    
    # ---------------------------------------------------------
    # 2. Evaluació del model amb el conjunt de validació del dataset KITTI.
    # ---------------------------------------------------------

    print("Iniciant la evaluació...")
    metrics = model.val(data='kitti.yaml', split='val', device=0)
    
    # ---------------------------------------------------------
    # 3. EXTRACCIÓN DE MÉTRICAS CLAVE
    # ---------------------------------------------------------
    # Extraemos las métricas de la evaluación para guardarlas por separado.
    # Ultralytics también guardará gráficas en la carpeta de resultados (como la matriz de confusión).
    map50 = metrics.box.map50           # mAP con IoU del 50%
    map50_95 = metrics.box.map          # mAP promediado de IoU 50% a 95%
    precision = metrics.box.mean_results()[0]  # P: Qué % de nuestras detecciones son correctas
    recall = metrics.box.mean_results()[1]     # R: Qué % de los vehículos reales fuimos capaces de detectar
    
    print("\n--- RESULTADOS DE LA EVALUACIÓN ---")
    print(f"Precisión (Precision) : {precision:.4f}")
    print(f"Exhaustividad (Recall): {recall:.4f}")
    print(f"mAP@50                : {map50:.4f}")
    print(f"mAP@50-95             : {map50_95:.4f}")
    
    # ---------------------------------------------------------
    # 4. Guardar les metriques en un fitxer CSV per a la seva posterior anàlisi.
    # ---------------------------------------------------------
    
    resultados_df = pd.DataFrame({
        'Metrica': ['Precision', 'Recall', 'mAP50', 'mAP50-95'],
        'Valor': [precision, recall, map50, map50_95]
    })
    
    resultados_df.to_csv('metricas_evaluacion.csv', index=False)
    print("\nMetriques guardades exitosament en 'metricas_evaluacion.csv'.")

if __name__ == '__main__':
    main()
