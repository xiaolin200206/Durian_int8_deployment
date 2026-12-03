#!/usr/bin/env python3
"""Post-hoc inferential statistics for the quant_v2 YOLO experiment.

Uses saved detections and tables only: no training and no model inference.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


MODEL_RE = re.compile(r"^(yolo11[nsm])_s(\d+)$")
LEVEL_RE = re.compile(r"^levels_(yolo11[nsm])_s(\d+)_(test|sabah|bentong)\.csv$")
DET_RE = re.compile(r"^(yolo11[nsm])_s(\d+)_(fp32|fp16|dyn|spt|spc|spch)__(.+)\.npz$")


def stable_seed(*parts) -> int:
    raw = "|".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little")


def percentile_ci(x, alpha=0.05):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return float("nan"), float("nan")
    return tuple(np.quantile(x, [alpha / 2, 1 - alpha / 2]).tolist())


def fmt_float(x):
    if x is None or not np.isfinite(float(x)):
        return "nan"
    return f"{float(x):.8f}"


def write_csv(path: Path, rows, fieldnames=None):
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_npz(path: Path):
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def split_dets(dets):
    """Convert compact NPZ arrays into score_all.evaluate's per-image tuples."""
    idx = np.asarray(dets["img_idx"], dtype=np.int64)
    return [
        (np.asarray(dets["boxes"])[idx == i],
         np.asarray(dets["cls"])[idx == i],
         np.asarray(dets["conf"])[idx == i])
        for i in range(len(dets["images"]))
    ]


def discover_seeds(results_dir: Path, model: str, fmt: str, domain: str):
    out = []
    for p in (results_dir / "dets").glob(f"{model}_s*_{fmt}__{domain}.npz"):
        m = DET_RE.match(p.name)
        if m and m.group(1) == model and m.group(3) == fmt and m.group(4) == domain:
            s = int(m.group(2))
            if (results_dir / "dets" / f"{model}_s{s}_fp32__{domain}.npz").exists():
                out.append(s)
    return sorted(set(out))


def load_ground_truth(score_all, data_dir: Path, domain: str, dets):
    from PIL import Image

    images, labels = score_all.list_set(data_dir, domain)
    expected = [Path(x).name for x in images]
    got = [str(x) for x in np.asarray(dets["images"]).tolist()]
    if got != expected:
        raise RuntimeError(
            f"Image order mismatch for {domain}: saved NPZ and dataset listing differ. "
            "Do not continue until the correct quant_v2_data is used."
        )
    out = []
    for im, lp in zip(images, labels):
        w, h = Image.open(im).size
        out.append(score_all.load_labels(lp, w, h))
    return out


def effect_worker(task):
    project = Path(task["project"])
    sys.path.insert(0, str(project))
    import score_all as S

    model, fmt, domain = task["model"], task["format"], task["domain"]
    results_dir, data_dir = Path(task["results_dir"]), Path(task["data_dir"])
    seeds = discover_seeds(results_dir, model, fmt, domain)
    if not seeds:
        raise RuntimeError(f"No paired NPZ files for {model} {fmt} {domain}")

    pairs = {}
    gt = None
    image_names = None
    for s in seeds:
        q = load_npz(results_dir / "dets" / f"{model}_s{s}_{fmt}__{domain}.npz")
        r = load_npz(results_dir / "dets" / f"{model}_s{s}_fp32__{domain}.npz")
        if list(q["images"]) != list(r["images"]):
            raise RuntimeError(f"Unpaired image order: {model} seed{s} {fmt} {domain}")
        if gt is None:
            gt = load_ground_truth(S, data_dir, domain, q)
            image_names = list(q["images"])
        elif list(q["images"]) != image_names:
            raise RuntimeError(f"Seed image order mismatch: {model} {domain}")
        pairs[s] = (split_dets(q), split_dets(r))

    point_by_seed = []
    for s in seeds:
        q, r = pairs[s]
        qmap = float(S.evaluate(q, gt)[1][0])
        rmap = float(S.evaluate(r, gt)[1][0])
        point_by_seed.append(rmap - qmap)
    point = float(np.mean(point_by_seed))

    n = len(gt)
    draws = np.empty(task["boot"], dtype=np.float64)
    for b in range(task["boot"]):
        seed_rng = np.random.default_rng(stable_seed(task["base_seed"], "seed", b))
        picked = seed_rng.choice(seeds, size=len(seeds), replace=True)
        vals = []
        for occurrence, s in enumerate(picked):
            # Same indices for FP32/quantized and for all formats/models in a domain.
            irng = np.random.default_rng(
                stable_seed(task["base_seed"], "image", domain, b, int(s), occurrence)
            )
            idx = irng.integers(0, n, size=n)
            q, r = pairs[int(s)]
            qmap = float(S.evaluate([q[i] for i in idx], [gt[i] for i in idx])[1][0])
            rmap = float(S.evaluate([r[i] for i in idx], [gt[i] for i in idx])[1][0])
            vals.append(rmap - qmap)
        draws[b] = np.mean(vals)

    lo, hi = percentile_ci(draws)
    return {
        "model": model,
        "format": fmt,
        "domain": domain,
        "n_seeds": len(seeds),
        "n_images": n,
        "point_damage": point,
        "ci_low": lo,
        "ci_high": hi,
        "p_damage_gt_0": float(np.mean(draws > 0)),
        "draws": draws,
    }


def rankdata(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    i = 0
    while i < len(a):
        j = i + 1
        while j < len(a) and a[order[j]] == a[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2 + 1
        i = j
    return ranks


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return float("nan")
    rx, ry = rankdata(x[mask]), rankdata(y[mask])
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def activation_analysis(mech_dir: Path, per_class_path: Path, domains, corr_boot, base_seed):
    pc = read_csv(per_class_path)
    perf = {}
    for r in pc:
        try:
            key = (r["model"], int(r["seed"]), r["set"], r["format"], r["cls"])
            perf[key] = (float(r["AP50"]), float(r["n_gt"]))
        except (KeyError, ValueError):
            continue

    observations = []
    for p in sorted(mech_dir.glob("levels_*.csv")):
        m = LEVEL_RE.match(p.name)
        if not m or m.group(3) not in domains:
            continue
        model, seed, domain = m.group(1), int(m.group(2)), m.group(3)
        by_class = defaultdict(list)
        for r in read_csv(p):
            cls = r.get("cls", r.get("class", r.get("cls_name", r.get("class_name", ""))))
            if cls:
                by_class[cls].append(r)
        for cls, rows in by_class.items():
            for fmt, suffix in (("spt", "levels_pt_median"), ("spc", "levels_pc_median"), ("spch", "levels_pc_median")):
                vals = []
                for r in rows:
                    per_level = []
                    for level in ("P3", "P4", "P5"):
                        try:
                            v = float(r[f"{level}_{suffix}"])
                            if np.isfinite(v):
                                per_level.append(v)
                        except (KeyError, ValueError):
                            pass
                    if per_level:
                        vals.append(float(np.mean(per_level)))
                fp = perf.get((model, seed, domain, "fp32", cls))
                q = perf.get((model, seed, domain, fmt, cls))
                if vals and fp and q and fp[1] >= 30:
                    observations.append({
                        "model": model, "seed": seed, "domain": domain, "class": cls,
                        "format": fmt, "activation_levels": float(np.median(vals)),
                        "ap50_damage": fp[0] - q[0], "n_gt": int(fp[1]),
                    })

    scopes = [("pooled", observations)]
    scopes += [(d, [o for o in observations if o["domain"] == d]) for d in domains]
    scopes += [(f"format={f}", [o for o in observations if o["format"] == f])
               for f in ("spt", "spc", "spch")]
    out = []
    for scope, obs in scopes:
        clusters = sorted(set((o["domain"], o["class"]) for o in obs))
        if len(obs) < 6 or len(clusters) < 3:
            continue
        point = spearman([o["activation_levels"] for o in obs], [o["ap50_damage"] for o in obs])
        by_cluster = defaultdict(list)
        for o in obs:
            by_cluster[(o["domain"], o["class"])].append(o)
        rng = np.random.default_rng(stable_seed(base_seed, "activation", scope))
        draws = []
        for _ in range(corr_boot):
            chosen = rng.choice(len(clusters), size=len(clusters), replace=True)
            sample = []
            for j in chosen:
                sample.extend(by_cluster[clusters[int(j)]])
            draws.append(spearman(
                [o["activation_levels"] for o in sample],
                [o["ap50_damage"] for o in sample],
            ))
        lo, hi = percentile_ci(draws)
        out.append({
            "scope": scope, "method": "Spearman; cluster bootstrap by domain×class",
            "rho": fmt_float(point), "ci_low": fmt_float(lo), "ci_high": fmt_float(hi),
            "n_observations": len(obs), "n_clusters": len(clusters),
        })
    return observations, out


def threshold_analysis(tables_dir: Path, domains):
    t2 = read_csv(tables_dir / "T2_damage.csv")
    t4 = read_csv(tables_dir / "T4_operating.csv")
    damage = {}
    for r in t2:
        if r.get("set") in domains and not r.get("set", "").endswith("_s050"):
            try:
                damage[(r["model"], r["set"], r["format"])] = max(0.0, float(r["abs_damage"]))
            except (KeyError, ValueError):
                pass
    recall = defaultdict(list)
    for r in t4:
        if r.get("set") in domains and "insufficient" not in r.get("flag", "").lower():
            try:
                recall[(r["model"], r["set"], r["format"])].append(max(0.0, float(r["recall_drop"])))
            except (KeyError, ValueError):
                pass
    map_tols = [0.005, 0.010, 0.015, 0.020, 0.030, 0.050]
    recall_tols = [0.02, 0.05, 0.10, 0.15]
    cells = []
    keys = sorted(damage)
    for mt in map_tols:
        for rt in recall_tols:
            for key in keys:
                model, domain, fmt = key
                rd = max(recall.get(key, [0.0]))
                cells.append({
                    "map_tolerance": mt, "recall_tolerance": rt, "model": model,
                    "domain": domain, "format": fmt, "abs_map50_damage": damage[key],
                    "worst_class_recall_drop": rd,
                    "accuracy_admissible": int(damage[key] <= mt and rd <= rt),
                })
    summary = []
    grouped = defaultdict(list)
    for r in cells:
        grouped[(r["map_tolerance"], r["recall_tolerance"], r["format"])].append(r)
    for (mt, rt, fmt), rows in sorted(grouped.items()):
        n_ok = sum(r["accuracy_admissible"] for r in rows)
        summary.append({
            "map_tolerance": mt, "recall_tolerance": rt, "format": fmt,
            "n_accuracy_admissible": n_ok, "n_total": len(rows),
            "proportion_accuracy_admissible": n_ok / len(rows),
            "note": "accuracy only; Pi5 latency/energy not included",
        })
    return cells, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=".")
    ap.add_argument("--data-dir", default="quant_v2_data")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--mech-dir", default="mech")
    ap.add_argument("--domains", nargs="+", default=["test", "sabah", "bentong"])
    ap.add_argument("--formats", nargs="+", default=["fp16", "dyn", "spt", "spc", "spch"])
    ap.add_argument("--models", nargs="+", default=["yolo11n", "yolo11s", "yolo11m"])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--corr-boot", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    project = Path(args.project).resolve()
    data_dir = (project / args.data_dir).resolve()
    results_dir = (project / args.results_dir).resolve()
    mech_dir = (project / args.mech_dir).resolve()
    out_dir = results_dir / "inference"
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(project))
    try:
        import score_all  # noqa: F401
    except Exception as e:
        raise SystemExit(f"Cannot import score_all.py from {project}: {e}")

    jobs = []
    for model in args.models:
        for fmt in args.formats:
            for domain in args.domains:
                if discover_seeds(results_dir, model, fmt, domain):
                    jobs.append({
                        "project": str(project), "data_dir": str(data_dir),
                        "results_dir": str(results_dir), "model": model, "format": fmt,
                        "domain": domain, "boot": args.boot, "base_seed": args.seed,
                    })
    if not jobs:
        raise SystemExit("No paired detection NPZ files found under results/dets")

    print(f"[1/4] Paired hierarchical bootstrap: {len(jobs)} cells × {args.boot} draws", flush=True)
    start = time.time()
    results = []
    workers = max(1, min(args.workers, len(jobs)))
    if workers == 1:
        iterator = map(effect_worker, jobs)
        for i, r in enumerate(iterator, 1):
            results.append(r)
            print(f"  {i}/{len(jobs)} {r['model']} {r['format']} {r['domain']}", flush=True)
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            for i, r in enumerate(pool.imap_unordered(effect_worker, jobs), 1):
                results.append(r)
                print(f"  {i}/{len(jobs)} {r['model']} {r['format']} {r['domain']}", flush=True)

    result_map = {(r["model"], r["format"], r["domain"]): r for r in results}
    effect_rows = []
    npz_payload = {}
    for key, r in sorted(result_map.items()):
        effect_rows.append({
            "model": r["model"], "format": r["format"], "domain": r["domain"],
            "n_seeds": r["n_seeds"], "n_images": r["n_images"],
            "point_damage": fmt_float(r["point_damage"]), "ci_low": fmt_float(r["ci_low"]),
            "ci_high": fmt_float(r["ci_high"]), "p_damage_gt_0": fmt_float(r["p_damage_gt_0"]),
            "effect_definition": "mAP50(FP32)-mAP50(format); positive=worse than FP32",
        })
        npz_payload["__".join(key)] = r["draws"]
    write_csv(out_dir / "bootstrap_damage_95ci.csv", effect_rows)
    np.savez_compressed(out_dir / "bootstrap_draws.npz", **npz_payload)

    domain_rows = []
    for model in args.models:
        for fmt in args.formats:
            base = result_map.get((model, fmt, "test"))
            if not base:
                continue
            for ext in [d for d in args.domains if d != "test"]:
                er = result_map.get((model, fmt, ext))
                if not er:
                    continue
                draws = er["draws"] - base["draws"]
                point = er["point_damage"] - base["point_damage"]
                lo, hi = percentile_ci(draws)
                domain_rows.append({
                    "model": model, "format": fmt, "contrast": f"{ext}-test",
                    "point_interaction": fmt_float(point), "ci_low": fmt_float(lo),
                    "ci_high": fmt_float(hi), "p_interaction_gt_0": fmt_float(np.mean(draws > 0)),
                    "interpretation": "positive=quantization damage is larger in external domain",
                })
    write_csv(out_dir / "interaction_format_by_domain.csv", domain_rows)

    size_rows = []
    for domain in args.domains:
        for fmt in args.formats:
            base = result_map.get(("yolo11n", fmt, domain))
            if not base:
                continue
            for model in ("yolo11s", "yolo11m"):
                er = result_map.get((model, fmt, domain))
                if not er:
                    continue
                draws = er["draws"] - base["draws"]
                point = er["point_damage"] - base["point_damage"]
                lo, hi = percentile_ci(draws)
                size_rows.append({
                    "domain": domain, "format": fmt, "contrast": f"{model}-yolo11n",
                    "point_interaction": fmt_float(point), "ci_low": fmt_float(lo),
                    "ci_high": fmt_float(hi), "p_interaction_gt_0": fmt_float(np.mean(draws > 0)),
                    "interpretation": "positive=larger model has more quantization damage",
                })
    write_csv(out_dir / "interaction_format_by_model_size.csv", size_rows)

    print("[2/4] Activation levels vs quantization damage", flush=True)
    obs, corr = activation_analysis(
        mech_dir, results_dir / "per_class.csv", args.domains, args.corr_boot, args.seed
    )
    write_csv(out_dir / "activation_damage_observations.csv", obs)
    write_csv(out_dir / "activation_damage_spearman_95ci.csv", corr)

    print("[3/4] Accuracy-threshold sensitivity", flush=True)
    cells, sens = threshold_analysis(results_dir / "tables", args.domains)
    write_csv(out_dir / "threshold_sensitivity_cells.csv", cells)
    write_csv(out_dir / "threshold_sensitivity_summary.csv", sens)

    manifest = {
        "created_unix": time.time(), "bootstrap_draws": args.boot,
        "correlation_bootstrap_draws": args.corr_boot, "seed": args.seed,
        "domains": args.domains, "models": args.models, "formats": args.formats,
        "paired_bootstrap": "resamples training seeds and, within selected seed, paired evaluation images",
        "interaction": "difference of paired bootstrap damage draws",
        "activation_ci": "Spearman correlation; cluster bootstrap by domain×class",
        "threshold_scope": "accuracy only; excludes Pi5 latency and energy",
        "elapsed_seconds": time.time() - start,
    }
    (out_dir / "inference_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    summary = f"""# Inferential statistics output

- `bootstrap_damage_95ci.csv`: image-level paired hierarchical-bootstrap 95% CIs, reported by model size, format, and domain/site.
- `interaction_format_by_domain.csv`: format × domain contrasts (Sabah/Bentong minus Peninsula test).
- `interaction_format_by_model_size.csv`: format × model-size contrasts (s/m minus n).
- `activation_damage_spearman_95ci.csv`: activation-level versus AP50-loss association with cluster-bootstrap 95% CI.
- `threshold_sensitivity_summary.csv`: accuracy-threshold sensitivity only. Pi5 latency/energy must be added before calling a setting deployment-admissible.
- `bootstrap_draws.npz`: raw bootstrap draws for reproducibility and figures.

Damage is defined as `mAP50(FP32) - mAP50(format)`, so a positive value means degradation.
"""
    (out_dir / "README.md").write_text(summary, encoding="utf-8")
    print(f"[4/4] DONE: {out_dir}", flush=True)
    print(f"Elapsed: {(time.time()-start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
