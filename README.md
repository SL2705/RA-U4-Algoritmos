# RA U4 - Algoritmos de Agrupación y Reducción de Dimensionalidad

Códigos de la Unidad 4 de Extracción de Conocimiento en Bases de Datos. El repositorio contiene dos prácticas independientes:

- **DBSCAN** para agrupar reportes de fallas de alumbrado público por densidad.
- **Autoencoder** para reducir ocho variables de clientes a un espacio latente de dos, tres o cuatro dimensiones.

## Contenido

```
DBSCAN/dbscan_alumbrado.py
Autoencoder/autoencoder_reduccion.py
evidencias/DBSCAN/
evidencias/Autoencoder/
requerimientos.txt
```

## Requerimientos

Python 3.10 o superior. Las librerías se instalan con:

```
pip install -r requerimientos.txt
```

## Ejecución

Desde la raíz del repositorio:

```
python DBSCAN/dbscan_alumbrado.py
python Autoencoder/autoencoder_reduccion.py
```

Cada script crea la carpeta `evidencias/` si no existe y guarda ahí sus gráficas y el archivo CSV con las métricas del barrido de hiperparámetros.

## DBSCAN

El script genera 320 reportes sintéticos: 270 distribuidos en cinco colonias y 50 capturas dispersas. Los datos se guardan en una base SQLite de una sola tabla y se agrupan con distancia de Haversine.

Se comparan ocho valores de `eps` (60 a 260 m) y seis valores de `min_samples` (3 a 10). La configuración elegida es `eps = 100 m` y `min_samples = 8`, con cinco zonas, 17.5 % de ruido, silueta de 0.915 e índice Davies-Bouldin de 0.117. La configuración previa de 150 m y 6 vecinos queda como referencia.

## Autoencoder

El script genera 450 clientes a partir de tres perfiles de compra (ocasional, frecuente y mayorista), estandariza las ocho variables y entrena un autoencoder con `MLPRegressor` de scikit-learn. Se comparan tres tamaños de espacio latente (2, 3 y 4), dos funciones de activación (`tanh` y `relu`) y dos tasas de aprendizaje (0.005 y 0.01).

La configuración elegida es 2D con activación `relu` y tasa 0.005: MSE de 0.0913, MAE de 0.2194, 90.87 % de varianza preservada, correlación de distancias de 0.9660 y silueta de 0.766 al aplicar K-Means con tres grupos.

## Evidencias

Las carpetas `evidencias/DBSCAN` y `evidencias/Autoencoder` contienen las gráficas, las capturas de consola y los archivos CSV generados en la ejecución.

## Autor

Leonardo Antonio Victorino Triana  
IDSM31
