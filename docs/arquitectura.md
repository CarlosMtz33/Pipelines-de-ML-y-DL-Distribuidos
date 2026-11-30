# Arquitectura

## Componentes

```mermaid
flowchart TB
    subgraph host1[Máquina del coordinador]
        CLI[client<br/>CLI gRPC]
        subgraph coord[Contenedor coordinator]
            SVC[CoordinatorService<br/>Submit · PullJob · Heartbeat · ReportResult ...]
            REAP[Vigilante<br/>cada 0.5 s]
            BUS[EventBus<br/>colas acotadas]
            DB[(SQLite<br/>/state/coordinator.db)]
            FS[(/state/results<br/>/state/checkpoints)]
        end
        DASH[Contenedor dashboard<br/>HTTP :8080]
        W1[Contenedor worker 1]
        W2[Contenedor worker 2]
    end
    subgraph host2[Otra máquina]
        W3[Contenedor worker 3]
    end
    CLI -- Submit / GetRequest --> SVC
    W1 & W2 & W3 -- "Heartbeat, PullJob,<br/>ReportProgress, SaveCheckpoint,<br/>ReportResult" --> SVC
    SVC --- DB
    SVC --- FS
    REAP --- DB
    SVC --> BUS
    BUS -- "WatchEvents (stream)" --> DASH
    DATA1[(data/prepared)] -.-> W1 & W2
    DATA2[(data/prepared copia)] -.-> W3
```

Decisiones:

- **Un solo servicio gRPC, el del coordinador.** Los nodos son clientes, así que no necesitan puertos abiertos y pueden estar en otra red mientras alcancen al coordinador.
- **Pull en vez de push (consumidores competidores).** El coordinador no tiene que saber cuánto espacio tiene cada nodo ni empujarle trabajos. Cada nodo pide cuando tiene un espacio libre, y los nodos rápidos terminan tomando más trabajos.
- **Datos: copia local en cada nodo** (opción 1 del enunciado). Es la más simple, no hay transferencia durante el entrenamiento y no crea un punto único de falla. El coordinador solo lee `VERSION`.
- **Estado del coordinador en SQLite** (modo WAL, `synchronous=FULL`). Cada cambio de estado se escribe antes de responder.
- **Checkpoints y modelos viajan por gRPC** al coordinador, que los guarda en `/state`. Así un nodo en otra máquina puede reanudar el checkpoint de un nodo caído sin un disco compartido.

## Estados de un trabajo

```mermaid
stateDiagram-v2
    [*] --> PENDING: Submit (job_id nuevo)
    PENDING --> RUNNING: PullJob (lease_id nuevo, plazo según modelo)
    RUNNING --> DONE: ReportResult éxito (primer resultado)
    RUNNING --> PENDING: nodo caído / plazo vencido / error<br/>(reassignments + 1)
    RUNNING --> FAILED: se agotaron MAX_ATTEMPTS
    FAILED --> PENDING: el usuario lo reenvía
    DONE --> DONE: resultado repetido → se descarta
```

Cada asignación lleva un `lease_id`. El avance, los checkpoints y los errores solo cuentan si vienen con el `lease_id` vigente. Un resultado **exitoso** se acepta aunque venga de una asignación anterior, porque el entrenamiento es determinista y daría lo mismo; lo importante es que se guarda **uno solo** por `job_id`.

## Secuencia: se cae un nodo a media CNN

```mermaid
sequenceDiagram
    participant N1 as Nodo 1
    participant C as Coordinador
    participant N2 as Nodo 2
    N1->>C: PullJob(accept=[cnn])
    C-->>N1: Assignment(job=ab12, lease=L1, plazo=1800s)
    loop cada época
        N1->>C: ReportProgress(ab12, L1, época, pérdida)
        N1->>C: SaveCheckpoint(ab12, L1, época)
    end
    Note over N1: docker kill (muere en la época 3)
    C->>C: vigilante: 3 heartbeats sin llegar → nodo 1 CAÍDO
    C->>C: ab12 RUNNING → PENDING (reassignments=1)
    N2->>C: PullJob(accept=[cnn])
    C-->>N2: Assignment(job=ab12, lease=L2, checkpoint época 2)
    Note over N2: reanuda en la época 3, no desde cero
    N2->>C: ReportResult(ab12, L2, métricas, modelo)
    C->>C: escritura atómica en /state/results/ab12 → DONE
```

## Secuencia: se cae el coordinador

1. Los nodos siguen entrenando lo que tenían. Sus heartbeats y reportes fallan con `UNAVAILABLE`, y reintentan con backoff y jitter.
2. Docker vuelve a levantar el coordinador (`restart: unless-stopped`). Al arrancar lee la cola de SQLite: los trabajos RUNNING conservan su `lease_id` y su plazo.
3. El primer heartbeat de cada nodo lo vuelve a registrar. Los resultados pendientes se entregan y se aceptan normalmente.
4. Si el dueño de un trabajo RUNNING no vuelve a latir en `RESTART_GRACE_S` (20 s), ese trabajo se reencola.

**Límite conocido:** mientras el coordinador está caído no se aceptan peticiones nuevas ni se reparte trabajo nuevo. Para evitarlo habría que replicar el coordinador (líder y seguidores con consenso, p. ej. Raft, o una base de datos replicada). Lo dejamos fuera porque el enunciado no lo pide y agrega mucha complejidad. Con el estado persistente, la caída solo pausa el sistema y no pierde trabajo.

## Planificación: por qué LPT

Con `SCHEDULING=lpt` la cola entrega primero los trabajos más costosos (CNN, luego MLP con más épocas y luego las regresiones). Si las CNN quedaran al final, uno o dos nodos estarían ocupados mientras los demás ya no tienen nada que hacer, y el tiempo total crecería. *Longest Processing Time first* es una heurística clásica para reducir el tiempo total (makespan) con varias máquinas. Lo comprobamos en el experimento EXP-04 de la bitácora: el mismo lote de 4 CNN en 2 nodos tardó **236.5 s con FIFO y 190.4 s con LPT (19.5 % menos)**. Con FIFO, la CNN más pesada salió al final y un nodo pasó más de 2 minutos sin trabajo; con LPT los dos nodos terminaron con 11 s de diferencia.

## Datos

- **nuScenes v1.0-mini**, preparado una sola vez con `data_prep/prepare_nuscenes.py` (servicio `prep` de Compose, con la misma imagen de los nodos, que ya trae `nuscenes-devkit`). Cada nodo tiene una copia local de `data/prepared` montada en solo lectura; el coordinador solo lee `VERSION` (`mini-795db8e5acae`), que entra al `job_id`.
- **Partición oficial de nuScenes:** prueba = `mini_val` (escenas 0103 y 0916); entrenamiento + validación = `mini_train`, de donde se apartan las escenas 0796 y 1094 para validar. El script comprueba que coincide con `nuscenes.utils.splits`.
- **Regresión** (lineal y MLP): 18,538 objetos; se predice `num_lidar_pts` a partir de distancia, tamaño, visibilidad y categoría. Métricas: R², MSE, RMSE y MAE.
- **CNN:** 13,341 recortes de cámara de 64 × 64 en 5 clases (moto, carro, autobús, peatón, bicicleta; ambulancia no existe en mini). Métricas: exactitud, exactitud balanceada y matriz de confusión normalizada. Como hay 3,955 carros y solo 118 bicicletas en entrenamiento, la pérdida usa pesos por clase (`class_weight=balanced`).

