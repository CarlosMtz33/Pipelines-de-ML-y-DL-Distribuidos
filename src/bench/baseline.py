"""Ejecución de referencia SIN sistema distribuido (T_base).

Corre los mismos trabajos que el lote (p. ej. grids/referencia.json), uno tras otro,
en un solo proceso, con el mismo código de pipeline y las mismas semillas. No usa
gRPC, ni coordinador, ni cola. Sus métricas son la referencia contra la que se
comparan las del sistema distribuido.

Uso (dentro de la imagen de nodo, con los mismos límites de CPU que un nodo):
  docker compose run --rm --no-deps worker python -m bench.baseline \
      --grid grids/referencia.json --out /results/baseline/run1.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

from common import models as M
from common.files import atomic_write_json


def expand_batch(spec: dict, data_version: str):
    """Mismos trabajos y mismos job_id que generaría el coordinador."""
    jobs, seen = [], set()
    for r in spec["requests"]:
        model = M.canonical_model(r["model"])
        seed = r.get("seed", spec.get("seed", 42))
        for cfg in M.expand_grid(r.get("config", {}), r.get("grid")):
            cfg = M.validate_config(model, cfg)
            job_id = M.compute_job_id(model, cfg, data_version, seed)
            if job_id not in seen:
                seen.add(job_id)
                jobs.append({"job_id": job_id, "model": model, "config": cfg, "seed": seed})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="grids/referencia.json")
    ap.add_argument("--data", default=os.environ.get("DATA_DIR", "/data"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t_start = time.time()
    import torch
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 2)))
    from pipelines import PIPELINES
    from pipelines.common import JobContext, load_dataset

    data = load_dataset(a.data)
    with open(a.grid, encoding="utf-8") as f:
        jobs = expand_batch(json.load(f), data.version)
    print(f"Línea base: {len(jobs)} trabajos, datos {data.version}", flush=True)

    results = {}
    for i, j in enumerate(jobs, 1):
        t = time.time()
        res = PIPELINES[j["model"]](j["config"], j["seed"], data, JobContext())
        dt = time.time() - t
        results[j["job_id"]] = {**j, "metrics": res.metrics, "train_seconds": dt}
        print(f"[{i}/{len(jobs)}] {j['model']:6s} {j['job_id']} {dt:7.1f}s", flush=True)

    total = time.time() - t_start
    atomic_write_json(a.out, {"data_version": data.version, "grid": a.grid,
                              "total_seconds_in_process": total,
                              "torch_threads": torch.get_num_threads(), "jobs": results})
    print(f"Total dentro del proceso: {total:.1f}s -> {a.out}")


if __name__ == "__main__":
    main()
