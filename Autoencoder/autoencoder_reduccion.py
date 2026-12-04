import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding="utf-8")
SALIDA = Path("evidencias/Autoencoder")
SALIDA.mkdir(parents=True, exist_ok=True)

# 450 clientes descritos con ocho variables
rng = np.random.default_rng(7)
n = 150
perfiles = {
    "Ocasional": [9_000, 1_200, 2, 450, 28, 2, 6, 3.6],
    "Frecuente": [22_000, 6_500, 9, 750, 35, 8, 18, 4.2],
    "Mayorista": [35_000, 14_000, 14, 1_450, 45, 22, 25, 4.0],
}
filas = []
for nombre, (ing, gasto, compras, ticket, edad, prods, visitas, sat) in perfiles.items():
    filas.append(pd.DataFrame({
        "ingreso": rng.normal(ing, ing * 0.12, n),
        "gasto": rng.normal(gasto, gasto * 0.15, n),
        "compras": rng.normal(compras, 1.5, n),
        "ticket": rng.normal(ticket, ticket * 0.10, n),
        "edad": rng.normal(edad, 5, n),
        "productos": rng.normal(prods, 2, n),
        "visitas": rng.normal(visitas, 3, n),
        "satisfaccion": rng.normal(sat, 0.25, n),
        "segmento": nombre,
    }))
datos = pd.concat(filas, ignore_index=True)
X = datos.drop(columns="segmento").to_numpy()
X_esc = StandardScaler().fit_transform(X)


def activar(valores, funcion):
    return np.tanh(valores) if funcion == "tanh" else np.maximum(0, valores)


def entrenar(dim, activacion, tasa, epocas=3000, semilla=0):
    modelo = MLPRegressor(hidden_layer_sizes=(dim,), activation=activacion,
                          solver="adam", learning_rate_init=tasa, max_iter=epocas,
                          tol=1e-7, random_state=semilla)
    modelo.fit(X_esc, X_esc)
    Z = activar(X_esc @ modelo.coefs_[0] + modelo.intercepts_[0], activacion)
    reconstruido = Z @ modelo.coefs_[1] + modelo.intercepts_[1]
    return modelo, Z, reconstruido


def varianza_preservada(reconstruido):
    ss_res = ((X_esc - reconstruido) ** 2).sum()
    ss_tot = ((X_esc - X_esc.mean(axis=0)) ** 2).sum()
    return 100 * (1 - ss_res / ss_tot)


def distancia_preservada(Z):
    pares = np.triu_indices(len(X_esc), 1)
    dist_original = np.linalg.norm(X_esc[:, None] - X_esc[None, :], axis=2)[pares]
    dist_latente = np.linalg.norm(Z[:, None] - Z[None, :], axis=2)[pares]
    return spearmanr(dist_original, dist_latente).statistic


DIMENSIONES = [2, 3, 4]
ACTIVACIONES = ["tanh", "relu"]
TASAS = [0.005, 0.01]
resultados = []
curvas = {}
latentes = {}

for dim in DIMENSIONES:
    for activacion in ACTIVACIONES:
        for tasa in TASAS:
            modelo, Z, reconstruido = entrenar(dim, activacion, tasa)
            etiquetas = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(Z)
            mse = float(((X_esc - reconstruido) ** 2).mean())
            mae = float(np.abs(X_esc - reconstruido).mean())
            resultados.append({
                "dimensiones": dim,
                "activacion": activacion,
                "tasa_aprendizaje": tasa,
                "varianza_%": round(varianza_preservada(reconstruido), 2),
                "distancias": round(distancia_preservada(Z), 4),
                "mse": round(mse, 4),
                "mae": round(mae, 4),
                "silueta_k3": round(silhouette_score(Z, etiquetas), 3),
                "epocas_reales": modelo.n_iter_,
            })
            curvas[(dim, activacion, tasa)] = modelo.loss_curve_
            latentes[(dim, activacion, tasa)] = Z

tabla = pd.DataFrame(resultados)
tabla.to_csv(SALIDA / "autoencoder_barrido.csv", index=False)

mejor = tabla.loc[tabla["silueta_k3"].idxmax()]
clave = (int(mejor["dimensiones"]), mejor["activacion"], float(mejor["tasa_aprendizaje"]))
Z = latentes[clave]

print("AUTOENCODER 8 -> ESPACIO LATENTE -> 8 | K-MEANS CON 3 CLUSTERS")
print(f"Clientes: {len(datos)} | Variables: 8 | Perfiles reales: 3")
print("\nBarrido de arquitectura, activacion y tasa de aprendizaje:")
print(tabla.to_string(index=False))
print(f"\nElegida: {int(mejor['dimensiones'])}D | activacion={mejor['activacion']} | "
      f"tasa={mejor['tasa_aprendizaje']} | epocas={int(mejor['epocas_reales'])}")
print(f"  MSE={mejor['mse']:.4f} | MAE={mejor['mae']:.4f} | "
      f"Varianza={mejor['varianza_%']:.2f}% | Distancias={mejor['distancias']:.4f} | "
      f"Silueta={mejor['silueta_k3']:.3f}")

base = tabla[(tabla["dimensiones"] == 2) & (tabla["activacion"] == "tanh") &
             (tabla["tasa_aprendizaje"] == 0.01)].iloc[0]
print(f"\nPrevia: 2D tanh tasa 0.01 -> MSE={base['mse']:.4f} | MAE={base['mae']:.4f} | "
      f"Varianza={base['varianza_%']:.2f}% | Distancias={base['distancias']:.4f} | "
      f"Silueta={base['silueta_k3']:.3f}")
print(f"Cambio de MSE: {(mejor['mse'] - base['mse']) / base['mse'] * 100:+.1f}%")

# Espacios latentes: configuracion previa y elegida
colores = {"Ocasional": "#4C78A8", "Frecuente": "#F58518", "Mayorista": "#54A24B"}


def graficar_latente(Z_graf, titulo, archivo):
    plt.figure(figsize=(8, 5.5))
    for nombre in perfiles:
        grupo = (datos["segmento"] == nombre).to_numpy()
        plt.scatter(Z_graf[grupo, 0], Z_graf[grupo, 1], s=24, alpha=0.75,
                    label=nombre, color=colores[nombre])
    plt.xlabel("Dimension latente 1")
    plt.ylabel("Dimension latente 2")
    plt.title(titulo)
    plt.legend(title="Segmento")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(SALIDA / archivo, dpi=220)
    plt.close()


Z_prev = latentes[(2, "tanh", 0.01)]
graficar_latente(Z_prev, "Espacio latente previo (2D, tanh, tasa 0.01)",
                 "autoencoder_espacio_latente_prev.png")
graficar_latente(Z, f"Espacio latente elegido ({int(mejor['dimensiones'])}D, "
                    f"{mejor['activacion']}, tasa {mejor['tasa_aprendizaje']})",
                 "autoencoder_espacio_latente.png")

# Curvas de perdida para las tres dimensiones con la mejor activacion y tasa
plt.figure(figsize=(8, 4.8))
for dim in DIMENSIONES:
    curva = curvas[(dim, mejor["activacion"], float(mejor["tasa_aprendizaje"]))]
    plt.plot(curva, label=f"{dim}D")
plt.xlabel("Epoca")
plt.ylabel("Perdida (MSE)")
plt.title("Descenso de la perdida durante el entrenamiento")
plt.legend(title="Espacio latente")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(SALIDA / "autoencoder_perdida.png", dpi=220)
plt.close()

# Perdida de la configuracion previa
plt.figure(figsize=(8, 4.8))
plt.plot(curvas[(2, "tanh", 0.01)], color="#4C78A8")
plt.xlabel("Epoca")
plt.ylabel("Perdida (MSE)")
plt.title("Perdida de la configuracion previa (2D, tanh, tasa 0.01)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(SALIDA / "autoencoder_perdida_prev.png", dpi=220)
plt.close()

# Comparativa de metricas
fig, ejes = plt.subplots(2, 2, figsize=(10, 7.5))
metricas = [("mse", "Error de reconstruccion (MSE)"),
            ("mae", "Error absoluto medio (MAE)"),
            ("varianza_%", "Varianza preservada (%)"),
            ("distancias", "Correlacion de distancias")]
for eje, (columna, titulo) in zip(ejes.ravel(), metricas):
    for activacion in ACTIVACIONES:
        for tasa in TASAS:
            sub = tabla[(tabla["activacion"] == activacion) &
                        (tabla["tasa_aprendizaje"] == tasa)]
            eje.plot(sub["dimensiones"], sub[columna], marker="o",
                     label=f"{activacion}, tasa {tasa}")
    eje.set(title=titulo, xlabel="Dimensiones latentes", xticks=DIMENSIONES)
    eje.grid(alpha=0.3)
ejes[0, 0].legend(fontsize=7)
fig.suptitle("Optimizacion de la arquitectura del autoencoder", fontsize=12)
fig.tight_layout()
fig.savefig(SALIDA / "autoencoder_optimizacion.png", dpi=220)
plt.close()

# Silueta de K-Means sobre el espacio latente
plt.figure(figsize=(8, 4.5))
etiquetas = [f"{int(f['dimensiones'])}D {f['activacion']}\ntasa {f['tasa_aprendizaje']}"
             for _, f in tabla.iterrows()]
plt.bar(range(len(tabla)), tabla["silueta_k3"], color="#4C78A8")
plt.xticks(range(len(tabla)), etiquetas, fontsize=7, rotation=45)
plt.ylabel("Silueta (k=3)")
plt.title("Calidad del agrupamiento en el espacio latente")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(SALIDA / "autoencoder_silueta.png", dpi=220)
plt.close()

print(f"\nArchivos generados en {SALIDA}/")
