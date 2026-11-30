# Servidor distribuido de pipelines de entrenamiento

Proyecto final de Sistemas Distribuidos (UAQ, quinto semestre).

El sistema recibe peticiones para entrenar tres modelos sobre nuScenes mini: regresión lineal, MLP y CNN. Convierte cada petición en trabajos con un `job_id` determinista y los reparte en paralelo entre varios nodos. Todo se comunica por gRPC y corre en contenedores Docker. Tolera la caída de un nodo, un nodo lento y la caída del propio coordinador.

## Integrantes

| Nombre | Matrícula |
|---|---|
| Carlos Samuel Martínez Medrano | 333383 |
| Jonathan Gamaliel Corona Silva | 294476 |
| Alex Jael Tenjhay Ramírez | 303196 |
| Diego Moreno Ojeda | 333354 |
| Daniel Santiago Párraga Anguiano | 333302 |

---

## Arquitectura en una página

```mermaid
flowchart LR
    U[Cliente CLI] -- "gRPC Submit / GetRequest" --> C
    subgraph C[Coordinador]
        Q[(Cola SQLite<br/>/state)]
        R[Vigilante:<br/>heartbeats y plazos]
    end
    W1[Nodo 1] -- "Heartbeat / PullJob /<br/>ReportProgress / ReportResult" --> C
    W2[Nodo 2] --> C
    W3[Nodo N] --> C
    D[Dashboard<br/>contenedor aparte] -- "gRPC WatchEvents (stream)" --> C
    B[Navegador] -- "HTTP + SSE" --> D
    DATA[(data/prepared<br/>copia local, solo lectura)] -.-> W1 & W2 & W3
```

- **Coordinador** (`src/coordinator/`): valida peticiones, expande el grid search, mantiene la cola (PENDING → RUNNING → DONE / FAILED) en SQLite y vigila heartbeats y plazos.
- **Nodos** (`src/worker/`): **piden** trabajo cuando tienen un espacio libre (consumidores competidores), entrenan y devuelven métricas y modelo. No exponen ningún puerto: siempre llaman ellos al coordinador.
- **Modelos** (`src/pipelines/`): `linear.py`, `mlp.py` y `cnn.py`, con la misma interfaz `run(config, seed, data, ctx)`.
- **Dashboard** (`src/dashboard/`): página en tiempo real alimentada por un flujo gRPC, en su propio contenedor.

Detalle en [docs/arquitectura.md](docs/arquitectura.md) y tabla de patrones en [docs/patrones.md](docs/patrones.md).

## Datos

- **nuScenes v1.0-mini**, con la **partición oficial**: prueba = `mini_val` (escenas 0103 y 0916); entrenamiento + validación = `mini_train`, de donde se apartan las escenas 0796 y 1094 para validar.
- **Regresión** (lineal y MLP): 18,538 objetos. Se predice `num_lidar_pts` a partir de distancia, tamaño, visibilidad y categoría. Métricas: R², MSE, RMSE y MAE.
- **CNN:** 13,341 recortes de 64 × 64 en 5 clases: moto, carro, autobús, peatón y bicicleta. Ambulancia no existe en mini. Métricas: exactitud, exactitud balanceada y matriz de confusión normalizada.
- Versión de los datos preparados: `mini-795db8e5acae` (archivo `data/prepared/VERSION`, que entra al `job_id`).

## Estructura del repositorio

```
proto/trainer.proto          contrato gRPC (un solo servicio: Coordinator)
src/common/                  validación, job_id, retry con backoff, escritura atómica, health check
src/coordinator/             server.py (servicio + vigilante), store.py (cola SQLite), events.py
src/worker/node.py           nodo: heartbeat, bulkhead, consumo de trabajos
src/pipelines/               linear.py, mlp.py, cnn.py y common.py (datos, métricas, checkpoints)
src/client/cli.py            cliente de línea de comandos
src/dashboard/               dashboard en tiempo real (app.py + index.html)
src/bench/baseline.py        ejecución SIN sistema (T_base y métricas de referencia)
scripts/benchmark.py         medición con 1, 2 y 4 nodos
data_prep/                   preparación de nuScenes, datos sintéticos y configuración de datos
grids/                       lote de referencia (34 trabajos), prueba rápida y experimentos
docker/                      Dockerfiles del coordinador, el nodo y el dashboard
docker-compose.yml           sistema completo en una máquina
docker-compose.node.yml      nodos en otra máquina
tests/                       pruebas de job_id, determinismo y un entrenamiento de cada modelo
docs/                        arquitectura, patrones, bitácora, guion de la demo y guía de estudio
```

## Cómo levantarlo desde cero

Requisitos: Docker Desktop con Compose v2. Para la medición, también Python 3.12 en la máquina. Los comandos son de PowerShell y se corren desde la raíz del proyecto.

**1. Datos.** `data/prepared/` no se sube a Git (pesa unos 170 MB). Hay dos formas de tenerlo:
- Copiarlo de otro integrante.
- Generarlo: descomprimir `nuscenes.zip`, poner en `.env` la ruta de la carpeta `nuscenes` (por ejemplo `NUSCENES_PATH=C:/datos/nuscenes`) y correr `docker compose run --rm prep`. Tarda unos minutos.

**2. Configuración.** Crear `.env` en la raíz. Estos son los valores que usamos (12 CPUs y 12 GB para Docker):

```
DATA_PATH=./data/prepared
NODE_CPUS=2.5
NODE_MEM=2500m
TORCH_THREADS=2
SLOTS=linear=4,mlp=2,cnn=1
MAX_JOBS=4
```

**3. Construir y levantar:**

```powershell
docker compose build
docker compose up -d --scale worker=3
docker compose --profile dashboard up -d dashboard
docker compose ps
```

Todos los contenedores deben quedar `(healthy)`. El dashboard está en http://localhost:8080.

## Uso

```powershell
# lote de prueba (8 trabajos) y lote de referencia (34 trabajos)
docker compose run --rm client batch grids/prueba_rapida.json --wait
docker compose run --rm client batch grids/referencia.json --wait

# un trabajo suelto (en PowerShell 5, las comillas del JSON van como \")
docker compose run --rm client submit --model cnn --seed 1 --config '{\"filters\": 8, \"epochs\": 10}'

# consultar
docker compose run --rm client request <request_id>
docker compose run --rm client status <job_id>
docker compose run --rm client list --state RUNNING
docker compose run --rm client download <job_id> --out modelos

# tabla para la bitácora
docker compose run --rm client bitacora <request_id> --id EXP-01
```

Un modelo que no sea `linear`, `mlp` o `cnn`, o una clave de configuración desconocida, se rechaza con **INVALID_ARGUMENT**. Los hiperparámetros de cada modelo, con sus valores por defecto, están en `SCHEMAS` de [`src/common/models.py`](src/common/models.py).

## Resultados del lote de referencia

| Modelo | Mejor configuración (por validación) | Validación | Prueba |
|---|---|---|---|
| Regresión lineal | Lasso, alpha 10 | RMSE 172.9 | R² −0.01 |
| MLP | [128, 64, 32], lr 0.0005, 60 épocas | RMSE 58.8, R² 0.88 | RMSE 70.4, R² 0.77 |
| CNN | 8 filtros, 64 px, lr 0.003, 72 épocas | exactitud 0.73 | exactitud 0.79 |

Tablas completas en `docs/bitacora_REF.md`. La bitácora con los 4 experimentos está en [docs/bitacora.md](docs/bitacora.md).

## Medición de la reducción de tiempo

```powershell
pip install -r requirements/coordinator.txt grpcio-tools==1.76.0
python -m grpc_tools.protoc -I proto --python_out=src --grpc_python_out=src proto/trainer.proto
docker compose build
docker compose down -v
python scripts\benchmark.py --nodes 1 2 4 --reps 3 --baseline-reps 3
```

- **T_base:** el lote de referencia corrido sin el sistema (`bench.baseline`) en un solo contenedor de nodo, con los mismos límites de CPU y memoria, contando el arranque del contenedor. Sus métricas son la referencia.
- **T_distribuido** con 1, 2 y 4 nodos: desde `docker compose up` hasta que termina el último trabajo, empezando cada vez con el estado vacío (`down -v`).
- **reducción(%) = (T_base − T_distribuido) / T_base × 100.** El enunciado trae esta fórmula con un error de paréntesis; usamos la correcta.
- El script compara las métricas de cada `job_id` contra la línea base y deja el reporte en `resultados/medicion_<fecha>.md`.

**Resultados** (una computadora, 3 corridas por configuración; reporte completo en [docs/reporte_medicion.md](docs/reporte_medicion.md)):

| Configuración | Tiempo promedio | Reducción | Aceleración |
|---|---|---|---|
| Sin distribuir (T_base) | 1694 s (28.2 min) | — | 1.00x |
| 1 nodo | 1753 s (29.2 min) | −3.5 % | 0.97x |
| 2 nodos | 1098 s (18.3 min) | 35.2 % | 1.54x |
| 4 nodos | 886 s (14.8 min) | 47.7 % | 1.91x |

En las tres configuraciones, las métricas de los 34 trabajos fueron idénticas a las de la ejecución sin distribuir.

## Configuración

| Variable | Dónde | Por defecto | Qué hace |
|---|---|---|---|
| `HEARTBEAT_INTERVAL_MS` | coordinador | 2000 | cada cuánto late cada nodo |
| `HEARTBEAT_MISSES` | coordinador | 3 | latidos perdidos seguidos para declarar caído un nodo |
| `TIMEOUT_LINEAR` / `_MLP` / `_CNN` | coordinador | 120 / 900 / 1800 s | plazo por trabajo según el modelo (una config puede traer `timeout_s`) |
| `MAX_ATTEMPTS` | coordinador | 4 | asignaciones máximas antes de marcar FAILED |
| `SCHEDULING` | coordinador | `lpt` | `lpt` = primero los trabajos más pesados; `fifo` = en orden de llegada |
| `RESTART_GRACE_S` | coordinador | 20 | tras reiniciar, cuánto esperar a que los nodos vuelvan antes de reencolar |
| `SLOTS` | nodo | `linear=4,mlp=2,cnn=1` | bulkhead: trabajos simultáneos por tipo de modelo |
| `MAX_JOBS` | nodo | 4 | trabajos simultáneos en total |
| `TORCH_THREADS` | nodo | 2 | hilos de PyTorch por nodo (igual en todas las mediciones) |
| `NODE_CPUS` / `NODE_MEM` | compose | 2 / 3g | límites de recursos del contenedor de nodo |
| `SLOW_FACTOR` | nodo | 0 | inyección de falla: segundos extra por época (nodo lento) |
| `DATA_PATH` / `NUSCENES_PATH` | compose | `./data/prepared` / `./nuscenes` | datos preparados / nuScenes descomprimido (solo para `prep`) |

## Qué pasa cuando algo falla

| Falla | Cómo se detecta | Qué hace el sistema |
|---|---|---|
| Se cae un nodo a media ejecución | faltan 3 heartbeats (~6 s) | el vigilante reencola sus trabajos; otro nodo los toma y **reanuda desde el último checkpoint** (MLP y CNN) |
| Nodo lento | vence el plazo del trabajo | se reencola, durante unos segundos no se le devuelve al mismo nodo y al nodo lento se le pide cancelar |
| Llega un resultado repetido | ya hay resultado para ese `job_id` | se descarta (`reason="duplicado"`); se queda el primero |
| El usuario envía el mismo trabajo dos veces | mismo `job_id` | no se encola otra vez; se devuelve el existente |
| Falla pasajera de red | gRPC `UNAVAILABLE` / `DEADLINE_EXCEEDED` | retry con backoff exponencial y jitter |
| Se cae el coordinador | — | la cola, los resultados y los checkpoints están en el volumen `/state`. Los nodos siguen entrenando, reintentan y, cuando el coordinador vuelve, se re-registran solos y entregan sus resultados |

**Límite conocido:** mientras el coordinador está caído no se aceptan trabajos nuevos. Es un punto único de falla para la admisión de trabajos, no para el trabajo en curso. Replicarlo (por ejemplo con Raft) queda fuera del alcance.

## Documentos

- [docs/arquitectura.md](docs/arquitectura.md): diagramas de componentes, estados y secuencia de una falla; decisiones de diseño y datos.
- [docs/patrones.md](docs/patrones.md): tabla de patrones, dónde está cada uno en el código y la prueba que lo demuestra.
- [docs/bitacora.md](docs/bitacora.md): bitácora de experimentos (REF y EXP-01 a EXP-04).
- [docs/demo.md](docs/demo.md): guion de la demostración en vivo.
- [docs/guia_estudio.md](docs/guia_estudio.md): preguntas que puede hacer el profesor y dónde está la respuesta.
- [docs/reporte_medicion.md](docs/reporte_medicion.md): reporte de medición, con la gráfica y la explicación de los resultados.
