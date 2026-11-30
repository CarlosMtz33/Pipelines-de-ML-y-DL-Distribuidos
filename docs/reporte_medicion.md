# Reporte de medición: reducción de tiempo

**Integrantes:** Carlos Samuel Martínez Medrano (333383), Jonathan Gamaliel Corona Silva (294476), Alex Jael Tenjhay Ramírez (303196), Diego Moreno Ojeda (333354), Daniel Santiago Párraga Anguiano (333302).

**Fecha de la medición:** 29 de noviembre de 2026.

Con 4 nodos el lote de referencia tarda **886 s contra 1694 s sin distribuir: una reducción de 47.7 %** (aceleración de 1.91x). Con 2 nodos la reducción es de 35.2 %, y con 1 nodo el sistema es 3.5 % más lento que correr los trabajos sin él. En las tres configuraciones, los 34 trabajos dieron **exactamente las mismas métricas** que la ejecución sin distribuir.

![Tiempo del lote de referencia por configuración](medicion.png)

## Resultados

| Configuración | Corridas | Promedio (s) | Desv. est. (s) | Mín (s) | Máx (s) | Reducción (%) | Aceleración |
|---|---|---|---|---|---|---|---|
| Sin distribuir (T_base) | 3 | 1694.3 | 41.1 | 1666.6 | 1741.5 | — | 1.00x |
| 1 nodo | 3 | 1752.9 | 16.0 | 1734.8 | 1765.1 | −3.5 | 0.97x |
| 2 nodos | 3 | 1098.4 | 2.2 | 1096.6 | 1100.8 | 35.2 | 1.54x |
| 4 nodos | 3 | 885.7 | 15.1 | 868.3 | 894.4 | 47.7 | 1.91x |

```latex
\text{reducción}(\%) = \frac{T_{base} - T_{dist}}{T_{base}} \times 100
```

El enunciado trae esta fórmula con un error de paréntesis (divide entre T_base × 100). Usamos la forma correcta de arriba.

## Cómo se midió

**Hardware:** una sola computadora con Windows y Docker Desktop (motor WSL 2), con 12 procesadores lógicos y 11.7 GB de memoria asignados a Docker. Procesador: **AMD Ryzen 5 7640HS** (6 núcleos físicos, 12 hilos), en una laptop. Todos los nodos corrieron como contenedores en esa misma máquina.

**Configuración de cada nodo:** `NODE_CPUS=2.5`, `NODE_MEM=2500m`, `TORCH_THREADS=2`, `SLOTS=linear=4,mlp=2,cnn=1`, `MAX_JOBS=4`. Planificación LPT (la de por defecto).

**Lote:** `grids/referencia.json`, 34 trabajos: 8 de regresión lineal, 18 de MLP y 8 de CNN (72 épocas cada una). Datos `mini-795db8e5acae`.

**Procedimiento** (`scripts/benchmark.py`, `python scripts\benchmark.py --nodes 1 2 4 --reps 3 --baseline-reps 3`):

1. **T_base:** el lote corrido sin el sistema (`src/bench/baseline.py`): sin coordinador, sin gRPC y sin cola, trabajo por trabajo, en **un** contenedor de nodo con los mismos límites de CPU y memoria. El tiempo incluye el arranque del contenedor.
2. **T_dist** con 1, 2 y 4 nodos: cada corrida empieza con `docker compose down -v`, con la cola vacía; si no, la idempotencia devolvería los resultados ya guardados. El tiempo va desde `docker compose up` hasta que termina el último trabajo, así que **incluye el arranque de los contenedores** (unos 10 s) y la carga de datos.
3. Tres corridas de cada configuración. La desviación estándar fue de 2 a 41 s, menos del 2.5 % del promedio en todos los casos.

## Las métricas son correctas

Para cada configuración se compararon las métricas de los 34 trabajos (por `job_id`) contra las de la ejecución sin distribuir, con tolerancia `rtol = 1e-4` y `atol = 1e-6`.

| Nodos | Lineal (8) | MLP (18) | CNN (8) | Máxima diferencia |
|---|---|---|---|---|
| 1 | 8 iguales | 18 iguales | 8 iguales | 0 |
| 2 | 8 iguales | 18 iguales | 8 iguales | 0 |
| 4 | 8 iguales | 18 iguales | 8 iguales | 0 |

La diferencia fue **exactamente cero**: repartir los trabajos entre nodos no cambia ningún resultado. Esto se debe a las semillas fijas, a los algoritmos deterministas de PyTorch y a que la inicialización de los pesos no depende de qué otros trabajos corren al mismo tiempo.

En ninguna corrida hubo trabajos fallidos ni reasignaciones.

## Por qué los números salen así

**Las 8 CNN son el 98 % del trabajo.** En cada corrida de la línea base sumaron entre 1642 y 1703 s, de 1665 a 1739 s de trabajo total; los 26 trabajos de regresión suman menos de 35 s. Así que el tiempo del lote depende casi solo de cómo se repartan las CNN, y una CNN no se puede partir entre nodos.

**1 nodo: 3.5 % más lento que sin distribuir (59 s más).** Con un solo nodo no hay nada en paralelo que ganar, y el sistema agrega costos:
- Unos 10 s de arranque de los contenedores y registro del nodo.
- La tolerancia a fallas: cada CNN sube un checkpoint por época (72 por CNN, 576 en total), con serialización, envío por gRPC y escritura atómica en el coordinador, y además reporta su avance en cada época.
- El nodo corre MLP y regresiones al mismo tiempo que una CNN dentro de sus mismos 2.5 CPUs, así que se frenan un poco entre sí.

Ese 3.5 % es el precio de poder sobrevivir a fallas; con 2 o más nodos queda muy por debajo de lo que se gana.

**2 nodos: 1.54x en lugar de 2x.** Dos razones:
- Aunque los dos nodos tienen sus propios CPUs, comparten la misma computadora (memoria, caché y ancho de banda). Cada CNN tardó en promedio **269 s con 2 nodos contra 215 s con 1 nodo** (25 % más lenta).
- Las 8 CNN tienen duraciones muy distintas (sin competir por la CPU, de ~56 s a ~437 s), así que no se pueden repartir en dos mitades exactamente iguales. LPT las acomoda lo mejor posible (en el EXP-04 de la bitácora, LPT tardó 19.5 % menos que FIFO).

Sin la competencia por la máquina, 2 nodos podrían acercarse a 2x (unos 840 s).

**4 nodos: 1.91x, y solo 12.5 puntos más que con 2 nodos.**
- **El trabajo más largo fija un mínimo.** Las dos CNN más pesadas (16 filtros, 64 px) tardan unos 430 s cada una corriendo solas, y ocupan cada una un nodo durante casi toda la corrida. Agregar nodos no las acelera: aun en el mejor caso, el lote no puede bajar de unos 440 s (3.8x).
- **La competencia por la máquina crece.** Con 4 nodos, cada CNN tardó en promedio **422 s, casi el doble que con 1 nodo**: 4 nodos × 2 hilos de PyTorch son 8 hilos de cálculo, más el coordinador, sobre un procesador de solo 6 núcleos físicos (los 12 "procesadores" que ve Docker son hilos que comparten núcleo de dos en dos).

**Cómo se reduciría más:** repartir los nodos en varias computadoras (`docker-compose.node.yml`), para que no compitan por la misma memoria y caché. Con 4 máquinas, el límite sería solo la CNN más pesada, de unos 440 s, en lugar de los 886 s medidos.

**Sobre el mínimo de 1 minuto por CNN:** las épocas (72) se fijaron para que la CNN más barata durara unos 70 s con el sistema corriendo. En la línea base, sin nada más en la máquina, esa CNN tardó 86 s en la primera corrida y 55 a 59 s en las otras dos. Si el profesor pide el minuto también en la línea base, basta con subir a unas 80 épocas y repetir la medición.

## Detalle de cada configuración

| Nodos | Arranque promedio | Trabajos por nodo (primera corrida) | Segundos promedio por trabajo |
|---|---|---|---|
| 1 | 9.8 s | 34 | CNN 215.0 · MLP 11.9 · lineal 0.1 |
| 2 | 9.8 s | 21 y 13 | CNN 269.1 · MLP 13.2 · lineal 0.1 |
| 4 | 10.8 s | 11, 9, 8 y 6 | CNN 422.4 · MLP 16.9 · lineal 0.1 |

Los datos completos de cada corrida están en `docs/medicion/medicion_20261129-135048.json`.
