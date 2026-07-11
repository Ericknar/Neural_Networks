import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_selection import mutual_info_regression

# El script vive en src/, asi que data/ y out/ estan un nivel arriba
DATA_DIR = "data"
OUT_DIR = "out"
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# 1. Cargar el dataset
# ─────────────────────────────────────────────
print("Cargando household_power_consumption...")
ruta_txt = os.path.join(DATA_DIR, "household_power_consumption.txt")
df = pd.read_csv(ruta_txt, sep=";", na_values=["?"], low_memory=False)
df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
df = df.set_index("datetime")
df = df.drop(columns=["Date", "Time"])

# ─────────────────────────────────────────────
# 2. Preparar los datos
#    Interpolamos faltantes y resampleamos a horas para que el
#    calculo de informacion mutua no tarde con 2M+ filas por minuto.
# ─────────────────────────────────────────────
df = df.astype("float32").interpolate(method="time")
df_hourly = df.resample("h").mean().dropna()

variables = df_hourly.columns.tolist()
X = df_hourly.values

print(f"Registros por hora: {len(df_hourly)}")
print(f"Variables: {variables}")

# ─────────────────────────────────────────────
# 3. Calcular la matriz de informacion mutua
#    mutual_info_regression estima MI(target, resto de variables)
#    usando un metodo de vecinos cercanos (no supone relacion lineal,
#    a diferencia de una matriz de correlacion de Pearson).
#    Se calcula fila por fila (cada variable como target) y luego se
#    simetriza promediando, ya que el estimador no es perfectamente
#    simetrico numericamente.
# ─────────────────────────────────────────────
n_vars = len(variables)
mi_matrix = np.zeros((n_vars, n_vars))

print("Calculando informacion mutua entre variables...")
for i, var_objetivo in enumerate(variables):
    y = X[:, i]
    mi_scores = mutual_info_regression(X, y, random_state=42)
    mi_matrix[i, :] = mi_scores

# Simetrizar (promedio entre MI(i,j) y MI(j,i))
mi_matrix = (mi_matrix + mi_matrix.T) / 2

mi_df = pd.DataFrame(mi_matrix, index=variables, columns=variables)
print("\nMatriz de informacion mutua:")
print(mi_df.round(3))

mi_df.to_csv(os.path.join(OUT_DIR, "matriz_informacion_mutua.csv"))

# ─────────────────────────────────────────────
# 4. Graficar como mapa de calor
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(mi_matrix, cmap="Reds")

ax.set_xticks(range(n_vars))
ax.set_yticks(range(n_vars))
ax.set_xticklabels(variables, rotation=45, ha="right")
ax.set_yticklabels(variables)

for i in range(n_vars):
    for j in range(n_vars):
        ax.text(j, i, f"{mi_matrix[i, j]:.2f}", ha="center", va="center",
                 color="white" if mi_matrix[i, j] > mi_matrix.max() * 0.6 else "black",
                 fontsize=8)

ax.set_title("Matriz de Informacion Mutua entre variables")
fig.colorbar(im, ax=ax, label="Informacion mutua (nats)")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "matriz_informacion_mutua.png"), dpi=150)
plt.show()

print(f"\nGrafica guardada en {os.path.join(OUT_DIR, 'matriz_informacion_mutua.png')}")
print(f"CSV guardado en {os.path.join(OUT_DIR, 'matriz_informacion_mutua.csv')}")