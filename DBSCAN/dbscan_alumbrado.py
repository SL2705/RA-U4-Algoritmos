import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

SALIDA = Path("evidencias/DBSCAN")
SALIDA.mkdir(parents=True, exist_ok=True)
RADIO_TIERRA_M = 6371000.0

# Datos sinteticos: 270 reportes en cinco colonias y 50 capturas dispersas
con = sqlite3.connect("reportes.db")
con.execute("""CREATE TABLE IF NOT EXISTS reportes (
                id INTEGER PRIMARY KEY,
                colonia TEXT,
                latitud REAL,
                longitud REAL)""")
con.execute("DELETE FROM reportes")

rng = np.random.default_rng(12)
zonas = [("Centro", 19.2830, -99.6560, 75),
         ("Universidad", 19.2885, -99.6420, 55),
         ("Industrial", 19.2705, -99.6680, 60),
         ("Norte", 19.3010, -99.6490, 45),
         ("Sur", 19.2600, -99.6520, 35)]
filas = []
for colonia, lat, lon, n in zonas:
    for _ in range(n):
        filas.append((colonia, lat + rng.normal(0, 0.0008), lon + rng.normal(0, 0.0008)))
for _ in range(50):
    filas.append(("Sin zona", rng.uniform(19.255, 19.305), rng.uniform(-99.675, -99.635)))

con.executemany("INSERT INTO reportes (colonia, latitud, longitud) VALUES (?, ?, ?)", filas)
con.commit()

datos = pd.read_sql("SELECT * FROM reportes", con)
coords = np.radians(datos[["latitud", "longitud"]].to_numpy())


def agrupar(eps_m, min_samples):
    modelo = DBSCAN(eps=eps_m / RADIO_TIERRA_M, min_samples=min_samples, metric="haversine")
    etiquetas = modelo.fit_predict(coords)
    validos = etiquetas != -1
    grupos = len(set(etiquetas[validos]))
    ruido = 100 * (~validos).mean()
    if grupos >= 2:
        silueta = silhouette_score(coords[validos], etiquetas[validos], metric="haversine")
        davies = davies_bouldin_score(coords[validos], etiquetas[validos])
    else:
        silueta = davies = np.nan
    return etiquetas, grupos, ruido, silueta, davies


# Barrido de eps y min_samples
eps_valores = [60, 80, 100, 120, 150, 180, 220, 260]
min_valores = [3, 4, 5, 6, 8, 10]
barrido = []
for eps_m in eps_valores:
    for min_samples in min_valores:
        _, grupos, ruido, silueta, davies = agrupar(eps_m, min_samples)
        barrido.append({"eps_m": eps_m, "min_samples": min_samples, "clusters": grupos,
                        "ruido_%": round(ruido, 2), "silueta": silueta, "davies_bouldin": davies})
tabla = pd.DataFrame(barrido)
tabla.to_csv(SALIDA / "dbscan_barrido.csv", index=False)

# Configuracion previa y mejor configuracion del barrido
etiquetas_prev, grupos_prev, ruido_prev, sil_prev, db_prev = agrupar(150, 6)
candidatos = tabla[(tabla["clusters"] == 5) & (tabla["ruido_%"] <= 18)].dropna(subset=["silueta"])
mejor = candidatos.loc[candidatos["silueta"].idxmax()]
etiquetas, grupos, ruido, silueta, davies = agrupar(int(mejor["eps_m"]), int(mejor["min_samples"]))
datos["cluster"] = etiquetas

resumen = datos.groupby("cluster").agg(
    reportes=("id", "count"),
    colonia=("colonia", lambda x: x.mode().iat[0]),
    latitud=("latitud", "mean"),
    longitud=("longitud", "mean")).reset_index()
resumen.loc[resumen["cluster"] == -1, "colonia"] = "Sin zona"
resumen.to_sql("resultados", con, if_exists="replace", index=False)

print("DBSCAN - REPORTES DE ALUMBRADO PUBLICO")
print(f"Registros: {len(datos)} | Zonas: 5 | Dispersos: 50")
print(f"\nPrevia: eps=150, min_samples=6 -> {grupos_prev} clusters, ruido {ruido_prev:.1f}%, "
      f"silueta {sil_prev:.3f}, Davies-Bouldin {db_prev:.3f}")
print("Mejores configuraciones del barrido:")
columnas = ["eps_m", "min_samples", "clusters", "ruido_%", "silueta", "davies_bouldin"]
print(candidatos.nlargest(5, "silueta")[columnas].round(3).to_string(index=False))
print(f"\nElegida: eps={int(mejor['eps_m'])}, min_samples={int(mejor['min_samples'])} -> "
      f"{grupos} clusters, ruido {ruido:.1f}%, silueta {silueta:.3f}, "
      f"Davies-Bouldin {davies:.3f}")
print(f"Mejora de silueta: {silueta - sil_prev:+.3f}")
print("\nResumen por cluster:")
print(resumen.round(5).to_string(index=False))

# Graficas del agrupamiento previo y del elegido
def graficar_clusters(etiquetas, titulo, archivo):
    aux = datos.copy()
    aux["cluster"] = etiquetas
    nombres_aux = aux[aux["cluster"] != -1].groupby("cluster")["colonia"].agg(
        lambda x: x.mode().iat[0]).to_dict()
    plt.figure(figsize=(8, 5.5))
    for c in sorted(aux["cluster"].unique()):
        grupo = aux[aux["cluster"] == c]
        if c == -1:
            plt.scatter(grupo["longitud"], grupo["latitud"], c="black", marker="x",
                        s=28, label="Ruido")
        else:
            plt.scatter(grupo["longitud"], grupo["latitud"], s=22,
                        label=f"{nombres_aux.get(c, f'Zona {c}')} ({len(grupo)})")
    plt.xlabel("Longitud")
    plt.ylabel("Latitud")
    plt.title(titulo)
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(SALIDA / archivo, dpi=220)
    plt.close()


graficar_clusters(etiquetas_prev, "Reportes agrupados con la configuracion previa (eps=150 m)",
                  "dbscan_clusters_prev.png")
graficar_clusters(etiquetas, f"Reportes agrupados con la configuracion elegida (eps={int(mejor['eps_m'])} m)",
                  "dbscan_clusters.png")

# Curva de distancia al quinto vecino para justificar eps
vecinos = NearestNeighbors(n_neighbors=6, metric="haversine").fit(coords)
distancias, _ = vecinos.kneighbors(coords)
kdist = np.sort(distancias[:, -1] * RADIO_TIERRA_M)
plt.figure(figsize=(8, 4.5))
plt.plot(kdist, color="#4C78A8")
plt.axhline(150, color="#E45756", linestyle="--", label="eps = 150 m")
plt.xlabel("Puntos ordenados por distancia")
plt.ylabel("Distancia al quinto vecino (m)")
plt.title("Curva k-distancia para elegir eps")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(SALIDA / "dbscan_kdistancia.png", dpi=220)
plt.close()

# Comparativa del barrido
fig, ejes = plt.subplots(2, 2, figsize=(10, 7.5))
for min_samples in min_valores:
    sub = tabla[tabla["min_samples"] == min_samples]
    ejes[0, 0].plot(sub["eps_m"], sub["silueta"], marker="o", label=f"min_samples={min_samples}")
    ejes[0, 1].plot(sub["eps_m"], sub["davies_bouldin"], marker="o")
    ejes[1, 0].plot(sub["eps_m"], sub["ruido_%"], marker="o")
    ejes[1, 1].plot(sub["eps_m"], sub["clusters"], marker="o")
ejes[0, 0].set_title("Indice de silueta (mayor es mejor)")
ejes[0, 1].set_title("Indice Davies-Bouldin (menor es mejor)")
ejes[1, 0].set_title("Porcentaje de ruido")
ejes[1, 1].set_title("Numero de clusters")
for eje in ejes.ravel():
    eje.set_xlabel("eps (m)")
    eje.grid(alpha=0.3)
ejes[0, 0].legend(fontsize=7)
fig.suptitle("Optimizacion de hiperparametros de DBSCAN", fontsize=12)
fig.tight_layout()
fig.savefig(SALIDA / "dbscan_optimizacion.png", dpi=220)
plt.close()

print(f"\nArchivos generados en {SALIDA}/")
con.close()
