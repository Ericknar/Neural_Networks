"""
Clasificación en tiempo real desde la cámara
- Abre la webcam y graba continuamente
- Reduce cada frame a 128x128 en escala de grises
- Lo evalúa en tu modelo entrenado
- Muestra la etiqueta resultante sobre el video

Requisitos:
    pip install opencv-python tensorflow numpy

Para salir: presiona la tecla 'q'
"""

import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ─────────────────────────────────────────────
# 1. CONFIGURACIÓN  (ajusta estas tres variables)
# ─────────────────────────────────────────────
RUTA_MODELO = "mi_modelo.keras"          # <-- ruta a tu modelo entrenado
CLASES = ["No sonríe", "Sonríe"]         # <-- etiquetas EN EL MISMO ORDEN que entrenaste
TAMANO = 128                             # tamaño al que se reduce (128x128)

# ─────────────────────────────────────────────
# 2. Cargar el modelo
# ─────────────────────────────────────────────
print("Cargando modelo...")
model = load_model(RUTA_MODELO)
print("Modelo cargado correctamente.")
model.summary()

# ─────────────────────────────────────────────
# 3. Abrir la cámara
# ─────────────────────────────────────────────
# El 0 es la cámara por defecto. Si tienes varias, prueba 1, 2, etc.
cam = cv2.VideoCapture(0)

if not cam.isOpened():
    print("ERROR: no se pudo abrir la cámara.")
    exit()

print("Cámara abierta. Presiona 'q' para salir.")

# ─────────────────────────────────────────────
# 4. Función de preprocesamiento
# ─────────────────────────────────────────────
def preprocesar(frame):
    """
    Convierte un frame de la cámara al formato que espera el modelo:
    escala de grises -> 128x128 -> normalizado [0,1] -> forma (1, 128, 128, 1)
    """
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)      # a escala de grises
    reducida = cv2.resize(gris, (TAMANO, TAMANO))       # a 128x128
    normalizada = reducida.astype("float32") / 255.0    # normalizar a [0,1]
    # Añadir dimensiones: (128,128) -> (1, 128, 128, 1)
    return normalizada.reshape(1, TAMANO, TAMANO, 1)

# ─────────────────────────────────────────────
# 5. Bucle principal (grabación continua)
# ─────────────────────────────────────────────
while True:
    ret, frame = cam.read()          # leer un frame
    if not ret:
        print("ERROR: no se recibió frame.")
        break

    # --- Clasificar el frame actual ---
    entrada = preprocesar(frame)
    pred = model.predict(entrada, verbose=0)[0]

    # Interpretar la salida según el tipo de modelo
    if len(pred) == 1:
        # Salida binaria (sigmoid): 1 sola neurona
        idx = int(pred[0] > 0.5)
        confianza = pred[0] if idx == 1 else 1 - pred[0]
    else:
        # Salida multiclase (softmax): varias neuronas
        idx = int(np.argmax(pred))
        confianza = float(np.max(pred))

    etiqueta = CLASES[idx] if idx < len(CLASES) else f"Clase {idx}"
    texto = f"{etiqueta}  ({confianza*100:.1f}%)"

    # --- Dibujar la etiqueta sobre el video ---
    # Rectángulo de fondo para que el texto se lea bien
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(frame, texto, (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    # Mostrar la ventana con el video
    cv2.imshow("Clasificacion en vivo - presiona 'q' para salir", frame)

    # Salir con 'q'
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ─────────────────────────────────────────────
# 6. Liberar recursos
# ─────────────────────────────────────────────
cam.release()
cv2.destroyAllWindows()
print("Cámara cerrada.")