# Guion de la demostración en vivo

Duración aproximada: 25 minutos (el lote de referencia tarda unos 17 con 3 nodos; los pasos 1 a 4 se hacen mientras corre). Todo corre en Docker, en la computadora de Samuel (12 CPUs, 12 GB para Docker). Cada paso lo puede correr cualquier integrante; ensáyenlo cambiando de persona.

Todos los comandos son de PowerShell, desde la carpeta `Proyecto final`.

## 0. Antes de entrar

```powershell
docker compose --profile dashboard down -v
docker compose up -d --scale worker=3
docker compose --profile dashboard up -d dashboard
docker compose ps
```

Los 5 contenedores (coordinador, 3 nodos y dashboard) deben decir `(healthy)`; los nodos tardan unos 20 s en pasar de `health: starting` a `healthy`. Abran http://localhost:8080 y déjenlo en pantalla. En otra terminal tengan el log del coordinador:

```powershell
docker compose logs -f coordinator
```

## 1. Envío del lote y paralelismo (2 min)

```powershell
docker compose run --rm client batch grids/referencia.json
```

Qué mostrar en el dashboard:
- Los 3 nodos entrenando trabajos de distinto tipo al mismo tiempo.
- Las CNN arrancan primero (LPT) y nunca hay más de una CNN por nodo (bulkhead).
- El avance por época, con la pérdida y la métrica de validación.

## 2. Envío repetido: idempotencia (1 min)

```powershell
docker compose run --rm client batch grids/referencia.json
```

Debe decir `nuevos=0` en las tres peticiones y dar los mismos `request_id`. En el dashboard aparece "Envío repetido (ya existía)" y el total de trabajos no sube.

## 3. Caída de un nodo a media CNN (3 min)

1. En el dashboard, esperen a que un nodo tenga una CNN con al menos un checkpoint ("ckpt 1" o más).
2. Vean qué contenedor es con `docker compose ps worker` y mátenlo:

    ```powershell
    docker kill pipelines-worker-2
    ```

3. Qué mostrar, en ~6 s:
    - En el dashboard, el nodo aparece **caído**.
    - En el log, `Nodo ... CAÍDO: 3 heartbeats sin llegar` y `Trabajo ... reencolado (nodo ... caído)`.
    - Otro nodo toma la CNN con `intento 2, reanuda desde época N`: no empieza de cero.
4. Cuando termine, `docker compose run --rm client status <job_id>` (con el `job_id` real) muestra `"attempts": 2`, `"reassignments": 1` y `"state": "DONE"`.
5. Regresen el nodo: `docker compose up -d --scale worker=3`.

## 4. Caída del coordinador (2 min)

Justo después de la caída del nodo, con el lote todavía corriendo:

```powershell
docker compose kill coordinator
docker compose run --rm client list
docker compose start coordinator
docker compose logs coordinator --tail 20
```

- El `list` falla mientras no hay coordinador.
- En los logs de los nodos (`docker compose logs worker --tail 20`) se ven los reintentos, pero **siguen entrenando**.
- Al volver: `Trabajos RUNNING recuperados del disco: N` y `Nodo nuevo: ...` cuando los nodos se reconectan solos. Nada se pierde ni se duplica.

## 5. Resultado del grid search (1 min)

Esperen a que termine el lote (unos 17 min desde el paso 1 con 3 nodos; mientras, expliquen la arquitectura con `docs/arquitectura.md`). Luego:

```powershell
docker compose run --rm client request req-badac2382698
```

Muestra los 8 trabajos de CNN y el **MEJOR** según la exactitud de validación. En el dashboard está en "Mejor resultado por modelo". Para mostrar la matriz de confusión normalizada: `docker compose run --rm client status <job_id>`.

## 6. Nodo lento: plazo vencido (2 min)

Va al final porque necesita la cola vacía: si hubiera trabajos pendientes, el nodo lento tomaría primero las CNN pesadas del lote y no el trabajo de prueba.

```powershell
docker compose run -d --name nodo-lento -e WORKER_ID=nodo-lento -e SLOW_FACTOR=20 worker
docker compose stop worker
docker compose run --rm client submit --model cnn --seed 777 --config '{\"filters\": 8, \"epochs\": 4, \"img_size\": 32, \"timeout_s\": 45}'
docker compose start worker
```

- El nodo lento tarda 20 s extra por época. A los 45 s vence el plazo: en el log aparece `reencolado (timeout (45s) en nodo-lento)` y otro nodo lo termina.
- En `docker logs nodo-lento` aparece que abandonó el trabajo.
- Al terminar: `docker rm -f nodo-lento`. Para repetir la prueba, cambien `--seed`, porque si no es el mismo trabajo y ya está terminado.

## Si algo sale mal en vivo

- Un nodo no queda `healthy`: `docker compose logs worker --tail 30`. Lo más común es que falte `data/prepared` o que su `VERSION` no coincida.
- El dashboard no carga: el sistema sigue funcionando sin él (es justo el punto del bulkhead). Muéstrenlo con `docker compose run --rm client list`.
- El puerto 50051 está ocupado: quedó un coordinador local corriendo. `Stop-Process -Id (Get-NetTCPConnection -LocalPort 50051 -State Listen).OwningProcess -Force`.
