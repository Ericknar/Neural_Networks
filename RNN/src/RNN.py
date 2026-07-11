import os
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_DIR = "data"
OUT_DIR = "out"
MODELS_DIR = os.path.join(OUT_DIR, "models")
LOG_PATH = os.path.join(OUT_DIR, "experimentos.csv")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ═══════════════════════════════════════════════
#  HIPERPARAMETROS DE ESTA CORRIDA
#  Cambia RUN_NAME y los valores de aqui abajo
#  para cada experimento nuevo.
# ═══════════════════════════════════════════════
RUN_NAME     = "run06_multivariado_completo_capa_extra"   # <-- nombre unico por experimento
NOTAS        = "Todas las variables con MI relevante: active_power, intensity, sub_metering 1,2,3 y capa extra de LSTM (64->32->32->1)"  # <-- notas opcionales sobre esta corrida

WINDOW       = 24      # horas de historia usadas para predecir
LSTM_UNITS   = 64
DENSE_UNITS  = 32
EPOCHS       = 30
BATCH_SIZE   = 128
PATIENCE     = 8
VAL_SPLIT    = 0.15
LEARNING_RATE = None   # None = usa el default de Adam (0.001)

# ─────────────────────────────────────────────
# 1. Cargar el dataset (local, ya descargado)
# ─────────────────────────────────────────────
print(f"[{RUN_NAME}] Cargando household_power_consumption...")
ruta_txt = os.path.join(DATA_DIR, "household_power_consumption.txt")
df = pd.read_csv(ruta_txt, sep=";", na_values=["?"], low_memory=False)
df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
df = df.set_index("datetime")

# ─────────────────────────────────────────────
# 2. Preparar los datos
# ─────────────────────────────────────────────
features = ["Global_active_power", "Global_intensity", 
            "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
data = df[features].astype("float32")
data = data.interpolate(method="time")
data = data.resample("h").mean().dropna().values
IDX_TARGET = features.index("Global_active_power")

SPLIT = int(0.8 * len(data))
media = data[:SPLIT].mean(axis=0)
desv  = data[:SPLIT].std(axis=0)
data_norm = (data - media) / desv

def crear_ventanas(serie, window, idx):
    X, y = [], []
    for i in range(len(serie) - window):
        X.append(serie[i : i + window])
        y.append(serie[i + window, idx])
    return np.array(X), np.array(y)

X, y = crear_ventanas(data_norm, WINDOW, IDX_TARGET)
X_train, X_test = X[:SPLIT], X[SPLIT:]
y_train, y_test = y[:SPLIT], y[SPLIT:]

print(f"Entrenamiento: {X_train.shape[0]} | Prueba: {X_test.shape[0]}")
print(f"Forma de entrada: {X.shape}  -> (muestras, {WINDOW} horas, 5 variables)")

# ─────────────────────────────────────────────
# 3. Construir la RED RECURRENTE (LSTM)
# ─────────────────────────────────────────────
model = Sequential([
    Input(shape=(WINDOW, 5)),  # 5 variables de entrada
    LSTM(64, activation="tanh", return_sequences=True),  # nueva
    LSTM(32, activation="tanh"),
    Dense(32, activation="relu"),
    Dense(1)
])

if LEARNING_RATE is not None:
    from tensorflow.keras.optimizers import Adam
    optimizer = Adam(learning_rate=LEARNING_RATE)
else:
    optimizer = "adam"

model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
model.summary()

# ─────────────────────────────────────────────
# 4. Entrenar
# ─────────────────────────────────────────────
hist = model.fit(
    X_train, y_train,
    epochs=EPOCHS, batch_size=BATCH_SIZE,
    validation_split=VAL_SPLIT,
    callbacks=[EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)],
    verbose=1
)

epocas_reales = len(hist.history["loss"])  # por si Early Stopping corto antes

# ─────────────────────────────────────────────
# 5. Evaluar (en kW reales)
# ─────────────────────────────────────────────
pred = model.predict(X_test).flatten()

def a_kw(v):
    return v * desv[IDX_TARGET] + media[IDX_TARGET]

y_test_kw = a_kw(y_test)
pred_kw   = a_kw(pred)

mae = mean_absolute_error(y_test_kw, pred_kw)
mse = mean_squared_error(y_test_kw, pred_kw)
rmse = np.sqrt(mse)

# ─────────────────────────────────────────────
# 5b. Convertir a un score de 0-100
#     Se normaliza el error contra el promedio real del consumo,
#     y se expresa como "que tan cerca del 100 (error cero) esta".
# ─────────────────────────────────────────────
promedio_real = y_test_kw.mean()
mae_pct = (mae / promedio_real) * 100
rmse_pct = (rmse / promedio_real) * 100

score_mae = max(0, 100 - mae_pct)
score_mse = max(0, 100 - rmse_pct)  # basado en RMSE, que si comparte unidades con MAE

print(f"\n{'='*45}")
print(f"  RED RECURRENTE (LSTM) - {RUN_NAME}")
print(f"  MAE:  {mae:.4f} kW   ->  Score: {score_mae:.1f}/100  (error {mae_pct:.1f}%)")
print(f"  RMSE: {rmse:.4f} kW  ->  Score: {score_mse:.1f}/100  (error {rmse_pct:.1f}%)")
print(f"  MSE:  {mse:.4f}")
print(f"{'='*45}")

# ─────────────────────────────────────────────
# 6. Guardar el modelo con el nombre de esta corrida
# ─────────────────────────────────────────────
ruta_modelo = os.path.join(MODELS_DIR, f"{RUN_NAME}.keras")
model.save(ruta_modelo)
print(f"Modelo guardado en {ruta_modelo}")

# ─────────────────────────────────────────────
# 7. Registrar la corrida en la bitacora (out/experimentos.csv)
#    Cada vez que corres el script con un RUN_NAME nuevo, se agrega
#    una fila nueva. Si repites un RUN_NAME, se sobrescribe esa fila.
# ─────────────────────────────────────────────
columnas = [
    "run_name", "timestamp", "window", "lstm_units", "dense_units",
    "epochs_config", "epochs_reales", "batch_size", "patience",
    "val_split", "learning_rate", "mae_kw", "mse", "rmse_kw",
    "score_mae_100", "score_mse_100", "notas"
]

fila = {
    "run_name": RUN_NAME,
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "window": WINDOW,
    "lstm_units": LSTM_UNITS,
    "dense_units": DENSE_UNITS,
    "epochs_config": EPOCHS,
    "epochs_reales": epocas_reales,
    "batch_size": BATCH_SIZE,
    "patience": PATIENCE,
    "val_split": VAL_SPLIT,
    "learning_rate": LEARNING_RATE if LEARNING_RATE is not None else "default(0.001)",
    "mae_kw": round(mae, 4),
    "mse": round(mse, 4),
    "rmse_kw": round(rmse, 4),
    "score_mae_100": round(score_mae, 1),
    "score_mse_100": round(score_mse, 1),
    "notas": NOTAS,
}

log_existe = os.path.isfile(LOG_PATH)
if log_existe:
    df_log = pd.read_csv(LOG_PATH)
    df_log = df_log[df_log["run_name"] != RUN_NAME]  # evita duplicados si repites el nombre
    df_log = pd.concat([df_log, pd.DataFrame([fila])], ignore_index=True)
else:
    df_log = pd.DataFrame([fila])

df_log.to_csv(LOG_PATH, index=False, columns=columnas)
print(f"Bitacora actualizada en {LOG_PATH}")

# ─────────────────────────────────────────────
# 8. Graficar curvas de entrenamiento
# ─────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(hist.history["loss"], label="Entrenamiento")
ax1.plot(hist.history["val_loss"], label="Validación")
ax1.set_title("Pérdida (MSE)")
ax1.set_xlabel("Época")
ax1.legend()

ax2.plot(hist.history["mae"], label="Entrenamiento")
ax2.plot(hist.history["val_mae"], label="Validación")
ax2.set_title("MAE")
ax2.set_xlabel("Época")
ax2.legend()

plt.suptitle(f"Curvas de entrenamiento - {RUN_NAME}")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, f"curvas_{RUN_NAME}.png"), dpi=150)
plt.show()

# ─────────────────────────────────────────────
# 9. Graficar prediccion vs valor real
# ─────────────────────────────────────────────
n = 300
plt.figure(figsize=(14, 5))
plt.plot(y_test_kw[:n], label="Real", color="#333", linewidth=1.8)
plt.plot(pred_kw[:n], label=f"LSTM (MAE={mae:.2f} kW, Score={score_mae:.0f}/100)", color="#2ecc71", linewidth=1)
plt.title(f"Red Recurrente (LSTM) - {RUN_NAME}")
plt.xlabel("Horas")
plt.ylabel("Potencia activa global (kW)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, f"resultado_{RUN_NAME}.png"), dpi=150)
plt.show()

print(f"\nGrafica de prediccion guardada en out/resultado_{RUN_NAME}.png")
print(f"Curvas de entrenamiento guardadas en out/curvas_{RUN_NAME}.png")