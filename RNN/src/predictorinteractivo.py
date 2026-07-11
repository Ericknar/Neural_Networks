import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

DATA_DIR = "data"
OUT_DIR = "out"
MODELS_DIR = os.path.join(OUT_DIR, "models")

# ═══════════════════════════════════════════════
#  CONFIGURACION
#  Debe coincidir EXACTAMENTE con el run que quieres
#  usar (mismas variables, mismo orden, mismo WINDOW).
#  Por defecto usa el mejor modelo: run04_multivariado.
# ═══════════════════════════════════════════════
NOMBRE_MODELO = "run04_multivariado"
FEATURES = ["Global_active_power", "Global_intensity", "Sub_metering_3"]
WINDOW = 24

UNIDADES = {
    "Global_active_power": "kW",
    "Global_reactive_power": "kW",
    "Voltage": "V",
    "Global_intensity": "A",
    "Sub_metering_1": "Wh",
    "Sub_metering_2": "Wh",
    "Sub_metering_3": "Wh",
}

RANGOS_TIPICOS = {
    # (minimo, maximo, valor_sugerido) - solo como referencia para el usuario
    "Global_active_power": (0.1, 6.0, 1.0),
    "Global_reactive_power": (0.0, 1.0, 0.1),
    "Voltage": (220.0, 245.0, 234.0),
    "Global_intensity": (0.2, 30.0, 5.0),
    "Sub_metering_1": (0.0, 80.0, 1.0),
    "Sub_metering_2": (0.0, 80.0, 2.0),
    "Sub_metering_3": (0.0, 20.0, 6.0),
}


def calcular_normalizacion():
    """
    Recrea EXACTAMENTE el mismo preprocesamiento usado al entrenar
    (RNN.py), para poder normalizar los valores manuales del usuario
    con la misma media/desviacion que vio el modelo durante el
    entrenamiento. Si esto no coincide, las predicciones salen mal.
    """
    ruta_txt = os.path.join(DATA_DIR, "household_power_consumption.txt")
    df = pd.read_csv(ruta_txt, sep=";", na_values=["?"], low_memory=False)
    df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    df = df.set_index("datetime")

    data = df[FEATURES].astype("float32")
    data = data.interpolate(method="time")
    data = data.resample("h").mean().dropna().values

    SPLIT = int(0.8 * len(data))
    media = data[:SPLIT].mean(axis=0)
    desv = data[:SPLIT].std(axis=0)
    return media, desv


def pedir_secuencia_manual():
    """
    Pide al usuario, hora por hora, los valores de cada variable.
    Ofrece un valor sugerido (Enter para aceptarlo).
    """
    print(f"\nVas a construir un escenario hipotetico de {WINDOW} horas de consumo.")
    print("Para cada hora te voy a pedir estos valores (Enter = usar el sugerido):\n")

    secuencia = np.zeros((WINDOW, len(FEATURES)), dtype="float32")

    for hora in range(WINDOW):
        print(f"--- Hora {hora + 1}/{WINDOW} ---")
        for j, feat in enumerate(FEATURES):
            unidad = UNIDADES.get(feat, "")
            _, _, sugerido = RANGOS_TIPICOS.get(feat, (0, 1, 0))
            entrada = input(f"  {feat} [{unidad}] (sugerido {sugerido}): ").strip()
            valor = float(entrada) if entrada != "" else sugerido
            secuencia[hora, j] = valor
    return secuencia


def usar_patron_tipico_editable():
    """
    Alternativa mas rapida: arranca con un patron "tipico" de 24 horas
    (curva de consumo hogareno realista) y deja al usuario editar solo
    las horas que quiera cambiar.
    """
    horas = np.arange(WINDOW)
    # Curva aproximada: baja en la madrugada, sube en la manana y en la noche
    patron_base = 0.6 + 1.4 * np.exp(-((horas - 8) ** 2) / 8) + 1.8 * np.exp(-((horas - 20) ** 2) / 10)

    secuencia = np.zeros((WINDOW, len(FEATURES)), dtype="float32")
    for j, feat in enumerate(FEATURES):
        if feat == "Global_active_power":
            secuencia[:, j] = patron_base
        elif feat == "Global_intensity":
            secuencia[:, j] = patron_base * 4.3  # relacion aprox. P=V*I
        elif feat == "Sub_metering_3":
            secuencia[:, j] = patron_base * 3.0
        else:
            _, _, sugerido = RANGOS_TIPICOS.get(feat, (0, 1, 0))
            secuencia[:, j] = sugerido

    print("\nPatron tipico de 24 horas generado (curva con picos en manana/noche).")
    print("Presiona Enter para cada hora si esta bien, o escribe un valor nuevo para cambiarla.\n")

    for hora in range(WINDOW):
        print(f"--- Hora {hora + 1}/{WINDOW} ---")
        for j, feat in enumerate(FEATURES):
            unidad = UNIDADES.get(feat, "")
            actual = round(float(secuencia[hora, j]), 2)
            entrada = input(f"  {feat} [{unidad}] (actual {actual}): ").strip()
            if entrada != "":
                secuencia[hora, j] = float(entrada)
    return secuencia


def predecir(model, secuencia, media, desv):
    idx_target = FEATURES.index("Global_active_power")

    secuencia_norm = (secuencia - media) / desv
    entrada_modelo = secuencia_norm[np.newaxis, :, :]  # (1, WINDOW, n_features)

    pred_norm = model.predict(entrada_modelo, verbose=0).flatten()[0]
    pred_kw = pred_norm * desv[idx_target] + media[idx_target]
    return pred_kw


def graficar(secuencia, pred_kw, media, desv):
    idx_target = FEATURES.index("Global_active_power")
    consumo_historico = secuencia[:, idx_target]

    horas_x = list(range(-WINDOW, 0))
    plt.figure(figsize=(11, 5))
    plt.plot(horas_x, consumo_historico, "o-", color="#333", label="Escenario ingresado (Global_active_power)")
    plt.plot([0], [pred_kw], "o", color="#2ecc71", markersize=12, label=f"Prediccion hora siguiente = {pred_kw:.2f} kW")
    plt.axvline(0, color="gray", linestyle="--", linewidth=1)
    plt.title(f"Predictor interactivo - {NOMBRE_MODELO}")
    plt.xlabel("Horas (0 = hora a predecir)")
    plt.ylabel("Potencia activa global (kW)")
    plt.legend()
    plt.tight_layout()

    ruta_out = os.path.join(OUT_DIR, "prediccion_interactiva.png")
    plt.savefig(ruta_out, dpi=150)
    plt.show()
    print(f"\nGrafica guardada en {ruta_out}")


def main():
    ruta_modelo = os.path.join(MODELS_DIR, f"{NOMBRE_MODELO}.keras")
    if not os.path.isfile(ruta_modelo):
        raise FileNotFoundError(
            f"No se encontro el modelo en '{ruta_modelo}'. Revisa que NOMBRE_MODELO "
            "coincida con el archivo .keras que quieres usar (sin la extension)."
        )

    print(f"Cargando modelo '{NOMBRE_MODELO}'...")
    model = load_model(ruta_modelo)

    print("Recalculando la normalizacion usada durante el entrenamiento...")
    media, desv = calcular_normalizacion()

    print("\n¿Como quieres construir el escenario de 24 horas?")
    print("  1) Empezar desde un patron tipico y editar solo lo que quiera cambiar (rapido)")
    print("  2) Meter los 24 valores manualmente, uno por uno (mas control)")
    modo = input("Elige 1 o 2: ").strip()

    if modo == "2":
        secuencia = pedir_secuencia_manual()
    else:
        secuencia = usar_patron_tipico_editable()

    pred_kw = predecir(model, secuencia, media, desv)

    print(f"\n{'='*45}")
    print(f"  PREDICCION - {NOMBRE_MODELO}")
    print(f"  Consumo estimado para la hora siguiente: {pred_kw:.3f} kW")
    print(f"{'='*45}")

    graficar(secuencia, pred_kw, media, desv)


if __name__ == "__main__":
    main()