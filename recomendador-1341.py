
# ============================================================
# UIII - ACT 8
# SISTEMA DE RECOMENDACION DE PRODUCTOS CON K-MEANS
#
# Nombre: Valeria Yaretzi Lopez Martinez
# Matricula: 1341
# Numero de lista: 36
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ============================================================
# 1. CONFIGURACION DE CARPETAS
# ============================================================

CARPETA_BASE = os.path.dirname(os.path.abspath(__file__))

CARPETA_DATOS = os.path.join(CARPETA_BASE, "datos-1341")
CARPETA_RESULTADOS = os.path.join(CARPETA_BASE, "resultados-1341")

os.makedirs(CARPETA_DATOS, exist_ok=True)
os.makedirs(CARPETA_RESULTADOS, exist_ok=True)

print("==========================================")
print("SISTEMA DE RECOMENDACION DE PRODUCTOS")
print("==========================================")

# ============================================================
# 2. CREAR DATOS DE CLIENTES
# ============================================================

datos_ecommerce = {
    "Cliente_ID": [
        f"C-{i:03d}" for i in range(1, 13)
    ],

    "Gasto_Mensual": [
        150, 180, 200, 1200, 1350, 1500,
        500, 550, 600, 1400, 170, 520
    ],

    "Frecuencia_Pedidos": [
        1, 2, 1, 12, 14, 15,
        5, 6, 5, 13, 2, 6
    ],

    "Categoria_Favorita": [
        "Accesorios", "Hogar", "Accesorios",
        "Laptops", "Smartphones", "Audio Pro",
        "Ropa", "Calzado", "Deportes",
        "Laptops", "Hogar", "Ropa"
    ]
}

df = pd.DataFrame(datos_ecommerce)

# Guardar datos originales
ruta_csv = os.path.join(
    CARPETA_DATOS,
    "compras_clientes-1341.csv"
)

df.to_csv(ruta_csv, index=False)

print("\n--- DATOS ORIGINALES DE CLIENTES ---")
print(df.head(6))


# ============================================================
# 3. PREPARAR LOS DATOS
# ============================================================

print("\n--- PREPARANDO DATOS PARA K-MEANS ---")

X = df[
    ["Gasto_Mensual", "Frecuencia_Pedidos"]
]

# Estandarizar los datos
scaler = StandardScaler()

X_escalado = scaler.fit_transform(X)

print("Datos estandarizados correctamente.")


# ============================================================
# 4. CREAR Y ENTRENAR MODELO K-MEANS
# ============================================================

print("\n--- ENTRENANDO MODELO K-MEANS ---")

modelo_kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["Segmento"] = modelo_kmeans.fit_predict(
    X_escalado
)

print("Modelo entrenado correctamente.")


# ============================================================
# 5. MOSTRAR CLIENTES AGRUPADOS
# ============================================================

print("\n--- CLIENTES AGRUPADOS POR EL MODELO ---")

print(
    df[
        [
            "Cliente_ID",
            "Gasto_Mensual",
            "Frecuencia_Pedidos",
            "Segmento"
        ]
    ]
)


# ============================================================
# 6. CATALOGO DE RECOMENDACIONES
# ============================================================

catalogo_recomendaciones = {

    0: "Ofertas Flash y Envios Gratis en Accesorios Economicos",

    1: "Membresia VIP, Preventa de Smartphones y Laptops de Gama Alta",

    2: "Descuentos 2x1 en Moda, Calzado y Articulos Deportivos"

}


# ============================================================
# 7. ASIGNAR RECOMENDACIONES A LOS CLIENTES
# ============================================================

df["Producto_Recomendado"] = df[
    "Segmento"
].map(catalogo_recomendaciones)

print("\n--- SISTEMA DE RECOMENDACION ACTIVO ---")

for _, fila in df.iterrows():

    print(
        f"Cliente {fila['Cliente_ID']} "
        f"(Grupo {fila['Segmento']}) "
        f"-> Recomendar: {fila['Producto_Recomendado']}"
    )


# ============================================================
# 8. GUARDAR RESULTADOS EN CSV
# ============================================================

ruta_resultados = os.path.join(
    CARPETA_RESULTADOS,
    "clientes-recomendaciones-1341.csv"
)

df.to_csv(ruta_resultados, index=False)

print("\nResultados guardados correctamente.")


# ============================================================
# 9. GRAFICA DE SEGMENTACION DE CLIENTES
# ============================================================

print("\nGenerando grafica de segmentacion...")

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="Frecuencia_Pedidos",
    y="Gasto_Mensual",
    hue="Segmento",
    palette="viridis",
    s=150
)

plt.title(
    "Segmentacion de Clientes para Recomendacion de Productos",
    fontsize=14
)

plt.xlabel(
    "Frecuencia de Compra (Pedidos al mes)",
    fontsize=11
)

plt.ylabel(
    "Gasto Mensual ($ USD)",
    fontsize=11
)

plt.legend(title="Cluster Asignado")

plt.grid(
    True,
    linestyle="--",
    alpha=0.5
)

plt.tight_layout()

# Guardar grafica
ruta_grafica = os.path.join(
    CARPETA_RESULTADOS,
    "segmentacion-clientes-1341.png"
)

plt.savefig(
    ruta_grafica,
    dpi=150,
    bbox_inches="tight"
)

print("Grafica guardada correctamente.")

plt.show()


# ============================================================
# 10. FINALIZAR PROGRAMA
# ============================================================

print("\n==========================================")
print("PROCESO COMPLETADO CORRECTAMENTE")
print("==========================================")

print("Datos guardados en:", CARPETA_DATOS)
print("Resultados guardados en:", CARPETA_RESULTADOS)

print("------------------------------------------")
print("Nombre: Valeria Yaretzi Lopez Martinez")
print("Matricula: 1341")
print("Numero de lista: 36")
print("------------------------------------------")
