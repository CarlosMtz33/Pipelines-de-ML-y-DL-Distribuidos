"""Medición de la reducción de tiempo con 1, 2 y 4 nodos (se corre en la máquina host).

Qué mide:
  T_base        = el lote corrido SIN sistema (bench.baseline) en un solo contenedor de
                  nodo, contando el arranque del contenedor.
  T_distribuido = desde "docker compose up" (coordinador + N nodos) hasta que el último
                  trabajo termina. Incluye arranque de contenedores y carga de datos.
  reducción(%)  = (T_base - T_distribuido) / T_base * 100

Cada medición empieza con el estado del coordinador vacío (docker compose down -v);
si no, la idempotencia devolvería los resultados ya guardados y el tiempo sería ~0.

Uso (desde la raíz del repo, con las imágenes ya construidas):
  python scripts/benchmark.py --nodes 1 2 4 --reps 3 --baseline-reps 3

Modo con nodos en otras máquinas (--mode remote): este script solo reinicia el
coordinador; los nodos remotos ya deben estar corriendo con docker-compose.node.yml
y se reconectan solos. En ese modo T_distribuido NO incluye el arranque de los nodos
remotos (repórtenlo así en el reporte).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import grpc  # noqa: E402

import trainer_pb2 as pb  # noqa: E402
import trainer_pb2_grpc as pb_grpc  # noqa: E402
from client.cli import submit_batch  # noqa: E402

SKIP_KEYS = {"n_train", "n_val", "n_test", "classes", "resumed_from_epoch"}


def compose(*args, check=True):
    cmd = ["docker", "compose", *args]
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT, check=check)


def stub(addr):
    return pb_grpc.CoordinatorStub(grpc.insecure_channel(addr))


def wait_ready_workers(s, n, timeout=600):
    t = time.time()
    while time.time() - t < timeout:
        try:
            snap = s.GetSnapshot(pb.SnapshotRequest(), timeout=3)
            ready = sum(w.alive and w.ready for w in snap.workers)
            if ready >= n:
                return ready
        except grpc.RpcError:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"no se registraron {n} nodos listos en {timeout}s")


def wait_done(s, request_ids, timeout=6 * 3600):
    t = time.time()
    while time.time() - t < timeout:
        try:
            sts = [s.GetRequest(pb.RequestQuery(request_id=r), timeout=10) for r in request_ids]
            if all(x.pending == 0 and x.running == 0 for x in sts):
                return sts
        except grpc.RpcError:
            pass
        time.sleep(0.5)
    raise TimeoutError("el lote no terminó")


def run_distributed(n, spec, addr, mode):
    compose("down", "-v", "--remove-orphans")
    t0 = time.time()
    if mode == "local":
        compose("up", "-d", "--scale", f"worker={n}", "coordinator", "worker")
    else:
        compose("up", "-d", "coordinator")
    s = stub(addr)
    wait_ready_workers(s, n)
    t_ready = time.time()
    reps = submit_batch(s, spec)
    sts = wait_done(s, [r.request_id for _, r in reps])
    t1 = time.time()
    jobs = {j.job_id: {"model": j.model, "state": j.state, "worker": j.worker_id,
                       "train_seconds": j.train_seconds, "reassignments": j.reassignments,
                       "metrics": json.loads(j.metrics_json) if j.metrics_json else {}}
            for st in sts for j in st.jobs}
    compose("down", "-v")
    return {"nodes": n, "total_seconds": t1 - t0, "startup_seconds": t_ready - t0,
            "compute_seconds": t1 - t_ready, "jobs": jobs,
            "failed": sum(j["state"] != "DONE" for j in jobs.values())}


def run_baseline(spec_path, k):
    out = f"/results/baseline/run{k}.json"
    t0 = time.time()
    compose("run", "--rm", "--no-deps", "worker", "python", "-m", "bench.baseline",
            "--grid", spec_path, "--out", out)
    total = time.time() - t0
    with open(os.path.join(ROOT, "resultados", "baseline", f"run{k}.json"), encoding="utf-8") as f:
        data = json.load(f)
    return {"total_seconds": total, "jobs": data["jobs"]}


def compare(ref_jobs, jobs, rtol, atol):
    """Compara métricas numéricas job por job. Devuelve resumen por modelo."""
    out = {}
    for job_id, j in jobs.items():
        r = ref_jobs.get(job_id)
        m = out.setdefault(j["model"], {"jobs": 0, "ok": 0, "max_abs_diff": 0.0, "missing": 0})
        m["jobs"] += 1
        if r is None or not j["metrics"]:
            m["missing"] += 1
            continue
        ok = True
        for key, ref_v in r["metrics"].items():
            v = j["metrics"].get(key)
            if key in SKIP_KEYS or isinstance(ref_v, (list, str)) or v is None:
                continue
            diff = abs(v - ref_v)
            m["max_abs_diff"] = max(m["max_abs_diff"], diff)
            if diff > atol + rtol * abs(ref_v):
                ok = False
        m["ok"] += ok
    return out


def stats(xs):
    return {"mean": statistics.mean(xs), "std": statistics.stdev(xs) if len(xs) > 1 else 0.0,
            "min": min(xs), "max": max(xs), "runs": xs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="grids/referencia.json")
    ap.add_argument("--nodes", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--baseline-reps", type=int, default=3)
    ap.add_argument("--baseline-file", default="", help="reusar un JSON de mediciones previo para T_base")
    ap.add_argument("--addr", default="localhost:50051")
    ap.add_argument("--mode", choices=["local", "remote"], default="local")
    ap.add_argument("--rtol", type=float, default=1e-4)
    ap.add_argument("--atol", type=float, default=1e-6)
    a = ap.parse_args()

    with open(os.path.join(ROOT, a.grid), encoding="utf-8") as f:
        spec = json.load(f)
    os.makedirs(os.path.join(ROOT, "resultados", "baseline"), exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")

    if a.baseline_file:
        with open(a.baseline_file, encoding="utf-8") as f:
            prev = json.load(f)
        base_runs, ref_jobs = prev["baseline"]["runs"], prev["reference_jobs"]
    else:
        compose("down", "-v", "--remove-orphans")
        base = [run_baseline(a.grid, k) for k in range(1, a.baseline_reps + 1)]
        base_runs, ref_jobs = [b["total_seconds"] for b in base], base[0]["jobs"]
    t_base = statistics.mean(base_runs)

    results = {}
    for n in a.nodes:
        runs = [run_distributed(n, spec, a.addr, a.mode) for _ in range(a.reps)]
        results[n] = {"total": stats([r["total_seconds"] for r in runs]),
                      "startup": stats([r["startup_seconds"] for r in runs]),
                      "failed_jobs": sum(r["failed"] for r in runs),
                      "reassignments": sum(j["reassignments"] for r in runs for j in r["jobs"].values()),
                      "metrics_check": compare(ref_jobs, runs[0]["jobs"], a.rtol, a.atol),
                      "per_model_train_seconds": {
                          m: statistics.mean(j["train_seconds"] for j in runs[0]["jobs"].values()
                                             if j["model"] == m)
                          for m in sorted({j["model"] for j in runs[0]["jobs"].values()})},
                      "jobs_per_worker": {w: sum(j["worker"] == w for j in runs[0]["jobs"].values())
                                          for w in sorted({j["worker"] for j in runs[0]["jobs"].values()})}}
        r = results[n]
        r["reduction_pct"] = (t_base - r["total"]["mean"]) / t_base * 100
        r["speedup"] = t_base / r["total"]["mean"]
        print(f"== {n} nodo(s): {r['total']['mean']:.1f}s ± {r['total']['std']:.1f} "
              f"reducción {r['reduction_pct']:.1f}%", flush=True)

    out = {"stamp": stamp, "grid": a.grid, "mode": a.mode, "tolerance": {"rtol": a.rtol, "atol": a.atol},
           "baseline": stats(base_runs), "reference_jobs": ref_jobs,
           "distributed": {str(k): v for k, v in results.items()}}
    jpath = os.path.join(ROOT, "resultados", f"medicion_{stamp}.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    md = render_markdown(out)
    mpath = os.path.join(ROOT, "resultados", f"medicion_{stamp}.md")
    with open(mpath, "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"Guardado: {jpath} y {mpath}")


def render_markdown(out):
    b = out["baseline"]
    lines = [f"# Medición de reducción de tiempo ({out['stamp']})", "",
             "**Integrantes:** _(nombres de todos los integrantes)_", "",
             "**Hardware:** _(CPU, núcleos y RAM de cada máquina; cuántos nodos por máquina; NODE_CPUS, "
             "NODE_MEM y TORCH_THREADS usados)_", "",
             f"Lote: `{out['grid']}` · modo: {out['mode']} · tolerancia de métricas: "
             f"rtol={out['tolerance']['rtol']}, atol={out['tolerance']['atol']}", "",
             "| Configuración | Corridas | Promedio (s) | Desv. est. (s) | Mín | Máx | Reducción (%) | Aceleración |",
             "|---|---|---|---|---|---|---|---|",
             f"| Sin distribuir (T_base) | {len(b['runs'])} | {b['mean']:.1f} | {b['std']:.1f} | "
             f"{b['min']:.1f} | {b['max']:.1f} | — | 1.00x |"]
    for n, r in out["distributed"].items():
        t = r["total"]
        lines.append(f"| {n} nodo(s) | {len(t['runs'])} | {t['mean']:.1f} | {t['std']:.1f} | "
                     f"{t['min']:.1f} | {t['max']:.1f} | {r['reduction_pct']:.1f} | {r['speedup']:.2f}x |")
    lines += ["", "Fórmula: reducción(%) = (T_base − T_distribuido) / T_base × 100. "
              "T_distribuido incluye arranque de contenedores y carga de datos.", "",
              "## Comparación de métricas contra la referencia (primera corrida de cada configuración)", "",
              "| Nodos | Modelo | Trabajos | Dentro de tolerancia | Máx. diferencia absoluta |",
              "|---|---|---|---|---|"]
    for n, r in out["distributed"].items():
        for model, m in sorted(r["metrics_check"].items()):
            lines.append(f"| {n} | {model} | {m['jobs']} | {m['ok']} | {m['max_abs_diff']:.3g} |")
    lines += ["", "## Detalle por configuración", ""]
    for n, r in out["distributed"].items():
        lines.append(f"- **{n} nodo(s)**: arranque promedio {r['startup']['mean']:.1f}s; "
                     f"trabajos fallidos {r['failed_jobs']}; reasignaciones {r['reassignments']}; "
                     f"trabajos por nodo {r['jobs_per_worker']}; segundos promedio por trabajo "
                     + ", ".join(f"{m}={s:.1f}" for m, s in r["per_model_train_seconds"].items()))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
