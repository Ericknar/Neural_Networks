"""
Clasificador de conteo de dedos (1 a 5)
TensorFlow / Keras
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Flatten, Dropout, Conv2D, MaxPooling2D, Input,
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ===============================================
# 0. Configuración
# ===============================================
DATA_DIR = "data/dataset_final"   # debe contener train/ y val/, cada una con 1/ 2/ 3/ 4/ 5/
OUT_DIR = "out"
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 80
NUM_CLASES = 5                # dedos: 1, 2, 3, 4, 5

# ---- Carpeta nueva para esta corrida: out/intento_001, intento_002, ... ----
os.makedirs(OUT_DIR, exist_ok=True)
previos = [d for d in os.listdir(OUT_DIR) if d.startswith("intento_")]
numeros = [int(d.split("_")[1]) for d in previos if d.split("_")[1].isdigit()]
NUM_INTENTO = max(numeros, default=0) + 1
RUN_DIR = os.path.join(OUT_DIR, f"intento_{NUM_INTENTO:03d}")
os.makedirs(RUN_DIR)
print(f"\n>>> Intento #{NUM_INTENTO} -> guardando en: {RUN_DIR}\n")

# ===============================================
# 1. Cargar y preparar los datos
# ===============================================
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=False,
)
val_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_gen = train_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "train"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    color_mode="grayscale",
)
val_gen = val_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "val"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    color_mode="grayscale",
    shuffle=False,  # importante para que las predicciones coincidan con las etiquetas reales
)

print(f"Clases detectadas: {train_gen.class_indices}")
print(f"Imágenes de entrenamiento: {train_gen.samples}  |  Imágenes de validación: {val_gen.samples}")

# ===============================================
# 2. Visualizar algunas muestras
# ===============================================
x_batch, y_batch = next(train_gen)
clases_nombres = {v: k for k, v in train_gen.class_indices.items()}

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flat):
    ax.imshow(x_batch[i].squeeze(), cmap="gray")
    clase_idx = int(np.argmax(y_batch[i]))
    ax.set_title(f"{clases_nombres[clase_idx]} dedos")
    ax.axis("off")
plt.suptitle("Muestras del dataset - conteo de dedos")
plt.tight_layout()
plt.savefig(os.path.join(RUN_DIR, "muestras_dataset.png"), dpi=150)
plt.show()

# ===============================================
# 3. Construir el modelo (CNN)
# ===============================================
model = Sequential([
    Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 1)),

    Conv2D(32, (3, 3), activation="relu", padding="same"),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation="relu", padding="same"),
    MaxPooling2D((2, 2)),

    Conv2D(128, (3, 3), activation="relu", padding="same"),
    MaxPooling2D((2, 2)),
    
    Conv2D(256, (3, 3), activation="relu", padding="same"),
    MaxPooling2D((2, 2)),


    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.3),
    Dense(NUM_CLASES, activation="softmax"),  # multiclase: 1 neurona por cantidad de dedos
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# ===============================================
# 4. Entrenar
# ===============================================
callbacks = [
    EarlyStopping(monitor="val_accuracy", patience=15, restore_best_weights=True, mode="max"),
    ModelCheckpoint(
        os.path.join(RUN_DIR, "mejor_modelo_dedos.keras"),
        monitor="val_accuracy", save_best_only=True, mode="max", verbose=1,
    ),
]

history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    callbacks=callbacks,
)

# ===============================================
# 5. Evaluar en el conjunto de validación
# ===============================================
loss, accuracy = model.evaluate(val_gen, verbose=0)
print(f"\n{'='*40}")
print(f"  Pérdida en validación : {loss:.4f}")
print(f"  Exactitud en validación: {accuracy*100:.2f}%")
print(f"{'='*40}")

# ===============================================
# 6. Reporte de clasificación y matriz de confusión
# ===============================================
val_gen.reset()
y_pred_prob = model.predict(val_gen)
y_pred_clases = np.argmax(y_pred_prob, axis=1)
y_real = val_gen.classes

nombres_clases = list(train_gen.class_indices.keys())

print("\nReporte de clasificación:")
print(classification_report(y_real, y_pred_clases, target_names=nombres_clases))

cm = confusion_matrix(y_real, y_pred_clases)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=nombres_clases, yticklabels=nombres_clases)
plt.xlabel("Predicción")
plt.ylabel("Real")
plt.title("Matriz de confusión - Conteo de dedos")
plt.tight_layout()
plt.savefig(os.path.join(RUN_DIR, "matriz_confusion.png"), dpi=150)
plt.show()

# ===============================================
# 7. Curvas de entrenamiento
# ===============================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history.history["loss"], label="Entrenamiento")
ax1.plot(history.history["val_loss"], label="Validación")
ax1.set_title("Pérdida")
ax1.set_xlabel("Época")
ax1.legend()

ax2.plot(history.history["accuracy"], label="Entrenamiento")
ax2.plot(history.history["val_accuracy"], label="Validación")
ax2.set_title("Exactitud")
ax2.set_xlabel("Época")
ax2.legend()

plt.suptitle("Curvas de entrenamiento")
plt.tight_layout()
plt.savefig(os.path.join(RUN_DIR, "curvas_entrenamiento.png"), dpi=150)
plt.show()

# ===============================================
# 8. Predicción sobre muestras aleatorias de validación
# ===============================================
print("\n--- Predicción sobre muestras aleatorias ---")
val_gen.reset()
x_val, y_val = next(val_gen)
indices = np.random.choice(len(x_val), min(5, len(x_val)), replace=False)

for idx in indices:
    img = x_val[idx]
    pred = model.predict(img[np.newaxis, ...], verbose=0)
    prob = pred[0]
    clase_predicha_idx = int(np.argmax(prob))
    clase_real_idx = int(np.argmax(y_val[idx]))
    clase_predicha = nombres_clases[clase_predicha_idx]
    clase_real = nombres_clases[clase_real_idx]
    confianza = float(prob[clase_predicha_idx]) * 100
    print(f"  Real: {clase_real:>2s} dedos | Predicho: {clase_predicha:>2s} dedos | Confianza: {confianza:.1f}%")

print(f"\nListo. Modelo y gráficas guardados en '{RUN_DIR}/'")