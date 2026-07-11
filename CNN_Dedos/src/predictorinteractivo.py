"""
Predictor de Conteo de Dedos (1 a 5)
Analiza todas las imágenes de tu carpeta y muestra resultados en consola

Requisitos:
    pip install tensorflow pillow numpy

Uso:
    1. Pon este script en la misma carpeta que tu modelo .keras (o ajusta RUTA_MODELO)
    2. Pon las imágenes a probar dentro de DIRECTORIO_IMAGENES
    3. Ejecuta en VS Code con ▶️
"""

import os
import numpy as np
from PIL import Image
import tensorflow as tf

# ────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ────────────────────────────────────────────────────────────────────────────
RUTA_MODELO         = "out/intento_004/mejor_modelo_dedos.keras"
DIRECTORIO_IMAGENES = "data/dataset_final/imagenes_a_probar"
EXTENSIONES         = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
TAMANO_IMAGEN       = (128, 128)          # debe coincidir con IMG_SIZE del entrenamiento

# Debe coincidir con train_gen.class_indices del entrenamiento.
# flow_from_directory ordena las carpetas alfabéticamente, así que con
# carpetas "1","2","3","4","5" el orden queda tal cual: {0:"1", 1:"2", ...}
CLASES = {0: "1", 1: "2", 2: "3", 3: "4", 4: "5"}

# ────────────────────────────────────────────────────────────────────────────
# 1. CARGAR MODELO
# ────────────────────────────────────────────────────────────────────────────
print("=" * 55)
print("  PREDICTOR DE CONTEO DE DEDOS")
print("=" * 55)
print(f"\nCargando modelo '{RUTA_MODELO}'...")

try:
    modelo = tf.keras.models.load_model(RUTA_MODELO)
    print("✔ Modelo cargado correctamente\n")
except Exception as e:
    print(f"✘ Error al cargar el modelo: {e}")
    raise


# ────────────────────────────────────────────────────────────────────────────
# 2. PRE-PROCESAMIENTO
# ────────────────────────────────────────────────────────────────────────────
def preprocesar_imagen(ruta_imagen):
    img = Image.open(ruta_imagen).convert("L")          # escala de grises, igual que en el entrenamiento
    img = img.resize(TAMANO_IMAGEN, Image.LANCZOS)
    arr = np.array(img, dtype="float32") / 255.0          # mismo rescale=1/255 que ImageDataGenerator
    return arr[np.newaxis, ..., np.newaxis]                # forma (1, 128, 128, 1)


# ────────────────────────────────────────────────────────────────────────────
# 3. ANALIZAR IMÁGENES
# ────────────────────────────────────────────────────────────────────────────
archivos = sorted([
    f for f in os.listdir(DIRECTORIO_IMAGENES)
    if f.lower().endswith(EXTENSIONES)
])

if not archivos:
    print(f"No se encontraron imágenes en:\n  {DIRECTORIO_IMAGENES}")
else:
    print(f"Se encontraron {len(archivos)} imagen(es) en la carpeta:\n")
    print(f"  {'Archivo':<35} {'Predicción':^12} {'Confianza':^10}")
    print(f"  {'-'*35} {'-'*12} {'-'*10}")

    for archivo in archivos:
        ruta_completa = os.path.join(DIRECTORIO_IMAGENES, archivo)
        try:
            X = preprocesar_imagen(ruta_completa)
            probs = modelo.predict(X, verbose=0)[0]        # salida softmax: 5 valores que suman 1

            clase_idx = int(np.argmax(probs))
            clase     = CLASES[clase_idx]
            confianza = float(probs[clase_idx]) * 100

            estado = "✔" if confianza >= 70 else "?"
            print(f"  {archivo:<35} {estado} {clase + ' dedos':^10}  {confianza:>6.1f}%")
        except Exception as e:
            print(f"  {archivo:<35} ✘ Error: {e}")

    print(f"\n{'='*55}")
    print("  Análisis completado.")
    print(f"{'='*55}\n")