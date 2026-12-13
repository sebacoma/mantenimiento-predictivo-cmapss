# Mantenimiento predictivo con NASA C-MAPSS (FD001)

Mini proyecto: predecir la vida útil restante (RUL) de motores turbofan a partir de sensores, y convertir esa predicción en una alerta de mantenimiento.

La lógica es la misma que se escala a flotas con telemetría (por ejemplo equipos mineros): sensores en el tiempo, pocas fallas reales, y una decisión de costo detrás de cada alerta.

## Datos

NASA C-MAPSS, subconjunto FD001: 100 motores de entrenamiento (corridos hasta la falla, 20.631 registros), 100 motores de test con RUL real conocida, 21 sensores. Son datos simulados.
Fuente: NASA Prognostics Data Repository (Saxena y Goebel, 2008). Descarga `train_FD001.txt`, `test_FD001.txt` y `RUL_FD001.txt` y ponlos en `data/`.

## Método

- 6 sensores sin variación se descartan; quedan 15.
- Objetivo con tope de 125 ciclos (práctica estándar en este benchmark).
- Variables: valor actual, media móvil de 10 ciclos y cambio reciente, calculadas solo con datos pasados (sin fuga).
- Validación cruzada de 5 particiones agrupadas por motor: nunca se mezclan ciclos de un mismo motor entre entrenamiento y validación.
- Evaluación final sobre el test oficial, en el último ciclo observado de cada motor.
- Modelos: baseline constante, regresión Ridge sobre sensores y gradient boosting con variables de ventana.

## Resultados

| Modelo | RMSE validación cruzada | RMSE test | Puntaje NASA (menor es mejor) |
| --- | --- | --- | --- |
| Baseline constante | 44,7 | 49,2 | 166.491 |
| Ridge sobre sensores | 21,6 | 20,6 | 1.225 |
| Gradient boosting con ventanas | 15,6 | 15,9 | 546 |

Alerta con umbral de 30 ciclos (fijado antes de entrenar): de 25 motores en zona crítica real se detectan 18 (72%) con 1 falsa alarma (95% de alertas correctas). Subir el umbral a 40 detecta 23 de 25 (92%) con 3 falsas alarmas (88% correctas). El umbral final es una decisión de costos, no del modelo.

## Límites

- Datos simulados, una condición de operación y un modo de falla.
- El barrido de umbrales se hizo sobre el test para ilustrar el compromiso; para producción se debe elegir con validación y con costos reales.
- Sin despliegue ni monitoreo en producción.

## Cómo reproducir

Ejecuta todo desde la raíz del repositorio (las rutas a `data/` son relativas). Los datos de NASA no se incluyen: descárgalos y déjalos en `data/` como se indica arriba.

```
pip install -r requirements.txt
python analysis.py   # genera results.json y preds_test.csv
python charts.py     # genera los gráficos (requiere preds_test.csv)
```

Las versiones en `requirements.txt` son las usadas para obtener los resultados reportados; la semilla fija (`SEED = 7`) hace el entrenamiento reproducible.

## Licencia

MIT. Ver `LICENSE`.
