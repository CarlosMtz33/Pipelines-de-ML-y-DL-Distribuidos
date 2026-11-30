# Patrones de diseño usados

## Núcleo (obligatorios)

| Patrón | Problema que resuelve aquí | Cómo lo aplicamos | Dónde está |
|---|---|---|---|
| **Coordinador con cola de trabajos** | Alguien tiene que convertir peticiones en trabajos, recordar el estado de cada uno y repartirlos. | El coordinador valida la petición, expande el grid (producto cartesiano), calcula el `job_id` de cada combinación y la guarda en una cola SQLite con estado PENDING / RUNNING / DONE / FAILED. Reasigna los trabajos de nodos caídos o con plazo vencido. | `coordinator/server.py` (`Submit`, `PullJob`, `_reap_once`), `coordinator/store.py` |
| **Health check y heartbeat** | Saber qué nodos siguen vivos y cuáles están listos para recibir trabajo. | Cada nodo llama `Heartbeat` cada 2 s. Si faltan 3 seguidos, el vigilante lo marca caído y reencola sus trabajos. Un nodo que todavía carga datos manda `ready=false` y no recibe trabajos. Docker también tiene `HEALTHCHECK` en el coordinador (grpc.health.v1) y en el nodo (último heartbeat reciente). | `worker/node.py` (`heartbeat_loop`), `coordinator/server.py` (`Heartbeat`, `_reap_once`), `common/healthcheck.py` |
| **Timeout (plazo)** | Un nodo lento o colgado no debe detener el lote para siempre. | Cada **llamada** gRPC lleva `timeout=`. Cada **trabajo** tiene un plazo según el modelo (lineal 120 s, MLP 900 s, CNN 1800 s, o `timeout_s` en la config). Si vence, el trabajo se reencola y al nodo se le pide cancelarlo. | `Settings.timeouts` y `_reap_once` en `server.py`; `timeout=` en `node.py` y `cli.py` |
| **Retry con backoff** | Fallas pasajeras de red o un coordinador que se está reiniciando. | Solo se reintentan `UNAVAILABLE`, `DEADLINE_EXCEEDED` y `RESOURCE_EXHAUSTED`. Espera aleatoria entre 0 y `min(tope, base·2^intento)` (*full jitter*) y un máximo de intentos. Es seguro porque todas las operaciones son idempotentes. | `common/retry.py`; usado en `node.py` (resultado, checkpoints) y `cli.py` |
| **Idempotencia (job_id)** | Los reintentos y reasignaciones no deben duplicar trabajos ni resultados. | `job_id = sha256(modelo, config canónica con defaults, versión de datos, semilla)`. Un envío repetido devuelve el trabajo existente. Hay un solo resultado por `job_id` (`UPDATE ... WHERE state != 'DONE'`). Los resultados se escriben a un temporal y se renombran (`os.replace`). Las semillas son fijas y la inicialización de pesos está protegida con un candado, así que repetir un trabajo da las mismas métricas. | `common/models.py` (`compute_job_id`), `store.py` (`add_job`, `finish`), `common/files.py`, `pipelines/common.py` (`build_seeded`) |

## Recomendados (usamos dos)

| Patrón | Problema que resuelve aquí | Cómo lo aplicamos | Dónde está |
|---|---|---|---|
| **Consumidores competidores** | Repartir bien trabajos de duración muy distinta (segundos vs. minutos) entre nodos de velocidad distinta. | Los nodos piden trabajo (`PullJob`) solo cuando tienen un espacio libre. Un nodo rápido pide más seguido y termina más trabajos, sin que el coordinador tenga que medir a nadie. La reclamación es atómica en SQLite, así que dos nodos no pueden tomar el mismo trabajo. | `node.py` (`pull_loop`), `store.py` (`claim_next`) |
| **Bulkhead** | Una CNN pesada no debe tirar al nodo, y el dashboard no debe afectar al entrenamiento. | (1) Espacios por tipo de modelo en cada nodo (`SLOTS=linear=4,mlp=2,cnn=1`) y un máximo total (`MAX_JOBS`). (2) Límites de CPU y memoria por contenedor en `docker-compose.yml`. (3) El dashboard corre en otro contenedor; el coordinador le da una cola acotada que descarta eventos si se llena y limita los suscriptores (`MAX_WATCHERS`). | `node.py` (`free_models`), `docker-compose.yml`, `coordinator/events.py` |

## Otras decisiones (no son patrones del curso, pero las justificamos)

| Decisión | Por qué |
|---|---|
| Checkpoints por `job_id` en el coordinador | Un MLP o una CNN reasignados reanudan desde la última época guardada y no empiezan de cero. Se guardan en el coordinador (y no en el disco del nodo) para que los pueda usar un nodo de **otra** máquina. |
| Lease (`lease_id`) por asignación | Distingue la asignación vigente de una vieja. El avance, los checkpoints y los errores de un nodo reemplazado se ignoran. |
| Planificación LPT | Primero los trabajos largos, para que no queden al final con los demás nodos sin nada que hacer (ver `arquitectura.md`). |
| No usamos Kafka, Embajador ni balanceador externo | La cola del coordinador ya cubre lo que haría Kafka para este tamaño de problema. Agregar un broker sería otro componente que puede fallar. |

## Evidencia: cómo comprobamos cada patrón

| Patrón | Prueba que lo demuestra | Qué se vio |
|---|---|---|
| Heartbeat | Matar un nodo a media CNN | En ~6 s el coordinador escribió `Nodo nodo-1 CAÍDO: 3 heartbeats sin llegar` y reencoló su trabajo |
| Checkpoints + reasignación | La misma prueba | El otro nodo tomó la CNN con `intento 2, reanuda desde época 4`; el trabajo terminó con `attempts=2`, `reassignments=1` y un solo resultado |
| Timeout | Nodo lento (`SLOW_FACTOR=20`) con `timeout_s=45` | `reencolado (timeout (45s) en nodo-lento)`; lo terminó otro nodo y el lento escribió `abandonado tras 45.8s` |
| Retry con backoff | Matar el coordinador con trabajos corriendo | Los nodos siguieron entrenando y reintentando (`SaveCheckpoint falló ... reintento en 0.4s`); al volver, `Trabajos RUNNING recuperados del disco: 2` y los resultados se aceptaron |
| Idempotencia | Enviar el mismo lote dos veces | `nuevos=0` y el mismo `request_id`; `tests/test_models.py` y `tests/test_determinismo.py` pasan; en EXP-03 un trabajo reentrenado desde cero dio exactamente las mismas métricas que en el lote de referencia |
| Consumidores competidores | Lote con 2 nodos | Dos CNN corriendo al mismo tiempo, una en cada nodo |
| Bulkhead | Cualquier lote | Ningún nodo corrió dos CNN a la vez (`cnn=1`); el dashboard se puede detener sin afectar el entrenamiento |
| LPT | EXP-04 | 236.5 s con FIFO contra 190.4 s con LPT |
