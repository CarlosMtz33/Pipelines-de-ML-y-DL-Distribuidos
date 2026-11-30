# Guía de estudio para la demostración

En la demo el profesor puede preguntarle a **cualquiera** sobre **cualquier** parte. Cada integrante debe poder responder estas preguntas sin ver a los demás, abriendo el archivo indicado. Repártanse la lectura y luego háganse las preguntas entre ustedes.

## Flujo general

1. **¿Qué pasa desde que escribo `client submit` hasta que tengo el modelo?**
   `cli.py:submit` → `server.py:Submit` (valida, expande el grid, calcula `job_id`, `store.add_job`) → un nodo llama `PullJob` → `store.claim_next` (PENDING→RUNNING con `lease_id` y plazo) → `node.py:run_job` → `pipelines/<modelo>.py:run` → `ReportResult` → `server.py:ReportResult` (escritura atómica, `store.finish`) → `client download` usa `GetModel`.
2. **¿Por qué los nodos piden trabajo en vez de que el coordinador se los mande?** Consumidores competidores. Ver `docs/patrones.md`.
3. **¿Dónde está la cola y qué pasa si se cae el coordinador?** `store.py` (SQLite en el volumen `/state`). Ver `docs/arquitectura.md`, "Secuencia: se cae el coordinador".

## Idempotencia

4. **¿Cómo se calcula el `job_id`? ¿Por qué `{"alpha": 1}` y `{"alpha": 1.0}` dan el mismo?** `models.py:validate_config` normaliza los tipos y llena los defaults, y `compute_job_id` hace el hash del JSON canónico (claves ordenadas).
5. **¿Por qué `checkpoint_every` y `timeout_s` no entran al `job_id`?** No cambian el resultado del entrenamiento (`NON_SEMANTIC_KEYS`).
6. **Si llegan dos resultados del mismo trabajo, ¿cuál se queda y cómo se garantiza?** El primero. `store.finish` hace `UPDATE … WHERE state != 'DONE'` y revisa `rowcount`.
7. **¿Qué es la escritura atómica y por qué hace falta?** `files.py`: se escribe a un temporal en el mismo directorio y luego `os.replace`. Nadie lee un archivo a medias.
8. **¿Por qué dos corridas del mismo trabajo dan exactamente las mismas métricas, aunque corran en paralelo con otros?** Semillas fijas, `torch.use_deterministic_algorithms`, generador propio por época para el orden de los lotes y `build_seeded` con candado (el generador global de PyTorch es compartido entre hilos). `tests/test_determinismo.py` lo comprueba.

## Tolerancia a fallos

9. **¿En cuánto tiempo se detecta un nodo caído y de qué depende?** `HEARTBEAT_INTERVAL_MS × HEARTBEAT_MISSES` = 2 s × 3 ≈ 6 s, más el medio segundo del vigilante.
10. **¿Qué diferencia hay entre el timeout de una llamada y el de un trabajo?** Llamada: `timeout=` en cada RPC (segundos). Trabajo: plazo de la asignación según el modelo, vigilado por `_reap_once`.
11. **¿Cómo sabe un nodo lento que ya no debe seguir?** Por la respuesta del heartbeat (`cancel_job_ids`) o del `ReportProgress` (`cancel=true`). El pipeline revisa `ctx.check_cancel()` en cada época.
12. **¿Cómo reanuda una CNN reasignada?** El checkpoint (modelo + optimizador + época + historial) se sube con `SaveCheckpoint` y se manda en el `Assignment`. `run_torch_training` lo carga y sigue desde esa época.
13. **¿Qué es un `lease_id` y qué problema evita?** Identifica la asignación vigente. Evita que el avance o el error de un nodo reemplazado afecten la asignación nueva.
14. **¿Qué errores se reintentan y cuáles no? ¿Qué es el jitter?** `retry.py`: solo los pasajeros. El jitter evita que todos los nodos reintenten al mismo tiempo.

## Medición

15. **¿Cómo se calcula la reducción de tiempo y qué incluye T_distribuido?** `scripts/benchmark.py`: incluye `docker compose up`, el registro de los nodos, la carga de datos y el lote completo.
16. **¿Por qué cada medición empieza con `down -v`?** Si no, la idempotencia devolvería los resultados ya guardados y el tiempo sería casi cero.
17. **¿Por qué con 4 nodos no se reduce el tiempo 4 veces?** Arranque de contenedores, núcleos compartidos si todo está en una máquina, el trabajo más largo (una CNN) fija un mínimo y la cola es fija. Expliquen sus números.
18. **¿Cómo comprueban que las métricas son correctas?** `compare()` en `benchmark.py` compara cada `job_id` contra la línea base, con `rtol` y `atol`.

## Datos y modelos

19. **¿Qué partición usaron y por qué?** La oficial de nuScenes, como pidió el profe: prueba = `mini_val` (0103 y 0916), entrenamiento + validación = `mini_train`, de donde se apartaron 0796 y 1094 para elegir el mejor modelo del grid (`data_prep/config_datos.json`).
20. **¿Qué clasifica la CNN y por qué no hay ambulancia?** Moto, carro, autobús, peatón y bicicleta. En v1.0-mini no hay ninguna ambulancia.
21. **¿Cómo se leen R², MSE y RMSE?** R² va de −∞ a 1: lo más cercano a 1 es mejor y un valor negativo es peor que predecir siempre el promedio. MSE y RMSE van de 0 a ∞: se quiere que lleguen a 0.
22. **¿Cómo se lee la matriz de confusión normalizada?** Filas = clase real, columnas = clase predicha. Lo ideal es 1 en la diagonal. Fuera de la diagonal están las confusiones (por ejemplo, motos que el modelo creyó carros).
23. **¿Por qué `class_weight=balanced`?** Hay 3,955 carros y solo 118 bicicletas en entrenamiento; sin pesos, la red ignora las clases raras (EXP-02).

## Docker y gRPC

24. **¿Qué hace cada Dockerfile y por qué hay dos etapas?** La primera genera el código gRPC desde el `.proto`; la segunda es la imagen final sin `grpcio-tools`.
25. **¿Cómo se limita la CPU y la memoria de un nodo?** `cpus` y `mem_limit` en `docker-compose.yml`, más `TORCH_THREADS`.
26. **¿Qué es un flujo (stream) de gRPC y dónde lo usan?** `WatchEvents`: el servidor manda eventos sin que el cliente pregunte. Lo usa el dashboard.
27. **¿Por qué gRPC 1.76 y no otra versión?** Con 1.71 encontramos que los canales de los nodos no se reconectaban tras matar al coordinador (`requirements/coordinator.txt`).

## Fallas que vimos en Windows (por si preguntan)

- Cerrar la pestaña de PowerShell no siempre mata el proceso: el coordinador viejo siguió vivo en segundo plano. Para simular una caída de verdad se usa `Stop-Process -Force` (en local) o `docker compose kill` (en Docker).
- Ctrl + C no detenía el coordinador en Windows porque esperaba sin plazo; se cambió a una espera con plazo corto en un ciclo (`server.py`, al final de `serve`).
