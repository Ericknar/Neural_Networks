import os
import numpy as np
import pandas as pd
import os


import matplotlib.pyplot as plt
from tensorflow.keras.utils import get_file
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Input
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.layers import LSTM


OUT_DIR = "out"
DATA_DIR = "data"

# ─────────────────────────────────────────────
# 1. Descargar el dataset
# ─────────────────────────────────────────────

ruta_csv = os.path.join(DATA_DIR, "jena_climate_2009_2016.csv")
df = pd.read_csv(ruta_csv)

# ─────────────────────────────────────────────
# 2. Preparar los datos  (idéntico al Código 1)
# ─────────────────────────────────────────────
features = ["p (mbar)", "T (degC)", "rh (%)"]
data = df[features].values.astype("float32")
data = data[::6]
IDX_TEMP = features.index("T (degC)")

SPLIT = int(0.8 * len(data))
media = data[:SPLIT].mean(axis=0)
desv  = data[:SPLIT].std(axis=0)
data_norm = (data - media) / desv

WINDOW = 24
def crear_ventanas(serie, window, idx):
    X, y = [], []
    for i in range(len(serie) - window):
        X.append(serie[i : i + window])
        y.append(serie[i + window, idx])
    return np.array(X), np.array(y)

X, y = crear_ventanas(data_norm, WINDOW, IDX_TEMP)
X_train, X_test = X[:SPLIT], X[SPLIT:]
y_train, y_test = y[:SPLIT], y[SPLIT:]

print(f"Entrenamiento: {X_train.shape[0]} | Prueba: {X_test.shape[0]}")
print(f"Forma de entrada: {X.shape}  -> (muestras, {WINDOW} horas, 3 variables)")

# ─────────────────────────────────────────────
# 3. Construir la RED RECURRENTE (LSTM)
# ─────────────────────────────────────────────
# NO se aplana la entrada. La capa LSTM recorre las 24 horas una por una,
# manteniendo un estado interno que le da "memoria" del pasado.
model = Sequential([
    Input(shape=(WINDOW, 3)),
    LSTM(64, activation="relu"),   # <-- la diferencia clave vs Código 1
    Dense(32, activation="relu"),
    Dense(1)
])
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
model.summary()

# ─────────────────────────────────────────────
# 4. Entrenar
# ─────────────────────────────────────────────
hist = model.fit(
    X_train, y_train,
    epochs=20, batch_size=128,
    validation_split=0.15,
    callbacks=[EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)],
    verbose=1
)

# ─────────────────────────────────────────────
# 5. Evaluar (en grados Celsius reales)
# ─────────────────────────────────────────────
pred = model.predict(X_test).flatten()

def a_celsius(v):
    return v * desv[IDX_TEMP] + media[IDX_TEMP]

y_test_c = a_celsius(y_test)
pred_c   = a_celsius(pred)

mae = mean_absolute_error(y_test_c, pred_c)
mse = mean_squared_error(y_test_c, pred_c)

print(f"\n{'='*45}")
print(f"  RED RECURRENTE (LSTM)")
print(f"  MAE: {mae:.4f} degC   |   MSE: {mse:.4f}")
print(f"{'='*45}")

# ─────────────────────────────────────────────
# 6. Graficar
# ─────────────────────────────────────────────
n = 300
plt.figure(figsize=(14, 5))
plt.plot(y_test_c[:n], label="Real", color="#333", linewidth=1.8)
plt.plot(pred_c[:n], label=f"LSTM (MAE={mae:.2f} degC)", color="#2ecc71", linewidth=1)
plt.title("Red Recurrente (LSTM) - Prediccion de temperatura")
plt.xlabel("Horas")
plt.ylabel("Temperatura (degC)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "resultado_rnn.png"), dpi=150)
plt.show()

print("Compara este MAE con el del CODIGO 1 (red densa).")