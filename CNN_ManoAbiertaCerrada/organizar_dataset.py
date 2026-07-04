"""
Organiza automáticamente un dataset de imágenes en carpetas train/val por clase.

Busca recursivamente en ORIGEN cualquier imagen que esté dentro de una carpeta
cuyo nombre contenga "abiert" o "cerrad" (sin importar mayúsculas/acentos/espacios),
y las reparte aleatoriamente en:

    data/
    ├── train/
    │   ├── abierta/
    │   └── cerrada/
    └── val/
        ├── abierta/
        └── cerrada/

Uso: ajusta ORIGEN a la ruta de tu carpeta con el dataset original y corre:
    python organizar_dataset.py
"""
import os
import shutil
import random

random.seed(42)

# ==== AJUSTA ESTA RUTA a donde tengas tu carpeta original con las imágenes ====
ORIGEN = "/home/ericknar/ManosCerradasAbiertas"  # carpeta que contiene subcarpetas con imágenes

# Carpeta destino (se crea sola, relativa a donde corras el script)
DESTINO = "data"

EXTENSIONES = {".jpg", ".jpeg", ".png"}
VAL_SPLIT = 0.2  # 20% para validación


def main():
    if not os.path.isdir(ORIGEN):
        print(f"ERROR: no existe la carpeta '{ORIGEN}'. Ajusta la variable ORIGEN en el script.")
        return

    # Limpia el destino si ya existía, para evitar mezclar corridas anteriores
    if os.path.exists(DESTINO):
        shutil.rmtree(DESTINO)

    for split in ["train", "val"]:
        for clase in ["abierta", "cerrada"]:
            os.makedirs(os.path.join(DESTINO, split, clase), exist_ok=True)

    # Clasificar cada imagen según el nombre de su carpeta contenedora
    archivos_por_clase = {"abierta": [], "cerrada": []}

    for root, dirs, files in os.walk(ORIGEN):
        ruta_lower = root.lower()
        if "abiert" in ruta_lower:
            clase = "abierta"
        elif "cerrad" in ruta_lower:
            clase = "cerrada"
        else:
            continue

        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext in EXTENSIONES:
                archivos_por_clase[clase].append(os.path.join(root, f))

    print("Imágenes encontradas por clase:")
    for clase, archivos in archivos_por_clase.items():
        print(f"  {clase}: {len(archivos)}")

    if sum(len(v) for v in archivos_por_clase.values()) == 0:
        print("\nNo se encontró ninguna imagen. Revisa que ORIGEN sea la ruta correcta")
        print("y que las carpetas contengan 'abiert' o 'cerrad' en su nombre.")
        return

    # Split aleatorio y copia
    resumen = {}
    for clase, archivos in archivos_por_clase.items():
        random.shuffle(archivos)
        n_val = int(len(archivos) * VAL_SPLIT)
        val_files = archivos[:n_val]
        train_files = archivos[n_val:]

        for grupo, lista in [("train", train_files), ("val", val_files)]:
            for i, path in enumerate(lista):
                ext = os.path.splitext(path)[1].lower()
                nombre_destino = f"{clase}_{grupo}_{i:04d}{ext}"
                destino_path = os.path.join(DESTINO, grupo, clase, nombre_destino)
                shutil.copy2(path, destino_path)

        resumen[clase] = {"train": len(train_files), "val": len(val_files)}

    print("\nResumen final:")
    for clase, counts in resumen.items():
        print(f"  {clase}: train={counts['train']}, val={counts['val']}")
    print(f"\nListo. Revisa la carpeta '{DESTINO}/'")


if __name__ == "__main__":
    main()