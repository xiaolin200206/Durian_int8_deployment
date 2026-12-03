"""
paper_tables.py - derive every number quoted in the manuscript from the result files.

Reads only files under results/ and data/, writes results/paper/*.csv and
results/paper/numbers.json. No model, image or GPU is needed.

  python scripts/paper_tables.py            (run from the repository root)

Conventions
  damage   = mAP50(FP32, same seed) - mAP50(format); positive = loss
  relative = damage / mAP50(FP32)
  speed-up = FP32 median latency / format median latency (Pi 5, 4 threads)
  energy   = battery-side energy per inference over 60 s blocks (absolute and
             above the idle baseline)
"""
import json, os, re

import numpy as np
import pandas as pd

R = "results"
OUT = os.path.join(R, "paper")
os.makedirs(OUT, exist_ok=True)
MODELS = ["yolo11n", "yolo11s", "yolo11m"]
FORMATS = ["fp16", "dyn", "spt", "spc", "spch"]
SETS = ["test", "sabah", "bentong"]
N = {}


def save(df, name):
    df.to_csv(os.path.join(OUT, name), index=False)
    return df


# ------------------------------------------------------------------ data
split = json.load(open("data/split_stats.json"))
pc = pd.read_csv(os.path.join(R, "per_class.csv"))
gt = (pc[(pc.format == "fp32") & (pc.seed == 0) & (pc.model == "yolo11n")]
      .pivot_table(index="cls", columns="set", values="n_gt", aggfunc="first"))
img = (pc[(pc.format == "fp32") & (pc.seed == 0) & (pc.model == "yolo11n")]
       .pivot_table(index="cls", columns="set", values="img_present", aggfunc="first"))
dm = pd.read_csv("data/data_manifest.csv")
bm = pd.read_csv("data/bentong_manifest.csv")
sab = dm[dm.set == "sabah"].copy()
sab["tree"] = sab.path.str.extract(r"([a-z]\d+t\d+)_", expand=False)
data_tab = pd.DataFrame({
    "class": gt.index,
    "train_boxes": [split["boxes"]["train"].get(c.replace("leaf_hopper", "leafhopper"), np.nan) for c in gt.index],
    "val_boxes": gt["val"].values, "test_boxes": gt["test"].values,
    "sabah_boxes": gt["sabah"].values, "bentong_boxes": gt["bentong"].values,
    "test_images": img["test"].values, "sabah_images": img["sabah"].values,
    "bentong_images": img["bentong"].values})
save(data_tab, "T_data.csv")
N["images"] = {"train": split["images"]["train"], "val": split["images"]["val"],
               "test": split["images"]["test"], "sabah": int((dm.set == "sabah").sum()),
               "bentong": int(len(bm))}
N["groups"] = split["groups"]
N["sabah_trees"] = int(sab.tree.nunique())
N["bentong_trees"] = int(bm.group.nunique())

# ------------------------------------------------------------------ accuracy
s = pd.read_csv(os.path.join(R, "summary.csv"))
fp = s[s.format == "fp32"].set_index(["model", "seed", "set"])
s = s[s.format != "fp32"].copy()
s["fp32"] = [fp.loc[(m, sd, st), "mAP50"] for m, sd, st in zip(s.model, s.seed, s.set)]
s["damage"] = s.fp32 - s.mAP50
fp32_tab = (fp.reset_index().groupby(["model", "set"]).agg(
    mAP50=("mAP50", "mean"), sd=("mAP50", "std"), mAP50_95=("mAP50_95", "mean")).reset_index())
save(fp32_tab.round(4), "T_fp32.csv")

ci = pd.read_csv(os.path.join(R, "step4/cluster_bootstrap/damage_ci.csv"))
ci = ci[ci.format.isin(FORMATS)]
val = (s[(s.set == "val") & s.format.isin(FORMATS)].groupby(["model", "format"])
       .damage.mean().rename("val_damage").reset_index())
dmg = ci.merge(val, on=["model", "format"], how="left")
dmg["excludes_0"] = (dmg.ci_low > 0) | (dmg.ci_high < 0)
save(dmg.round(4), "T_damage_ci.csv")
N["fp16_max_abs_damage_all_cells"] = float(
    s[s.format == "fp16"].groupby(["model", "set"]).damage.mean().abs().max())

# ------------------------------------------------------------------ Pi 5
L = pd.read_csv(os.path.join(R, "pi5/latency_pi5_peninsula.csv"))
lat = L.groupby(["model", "format"]).median_ms.agg(["mean", "std"]).rename(
    columns={"mean": "latency_ms", "std": "latency_sd"})
E = pd.read_csv(os.path.join(R, "pi5/energy_pi5_battery_60s_summary.csv"))
en = E.groupby(["model", "format"]).agg(
    fps=("throughput_fps", "mean"), power_w=("battery_power_mean_w", "mean"),
    e_abs=("energy_abs_j_per_inference", "mean"), e_abs_sd=("energy_abs_j_per_inference", "std"),
    e_inc=("energy_incremental_j_per_inference", "mean"),
    e_inc_sd=("energy_incremental_j_per_inference", "std"))
hw = lat.join(en).reset_index()
qm = json.load(open("data/quant_manifest.json"))
hw["size_mb"] = [qm[f"{m}_s0"][f]["mb"] for m, f in zip(hw.model, hw.format)]
ref = hw[hw.format == "fp32"].set_index("model")
hw["speedup"] = [ref.loc[m, "latency_ms"] / v for m, v in zip(hw.model, hw.latency_ms)]
hw["energy_saving_abs"] = [1 - v / ref.loc[m, "e_abs"] for m, v in zip(hw.model, hw.e_abs)]
hw["energy_saving_inc"] = [1 - v / ref.loc[m, "e_inc"] for m, v in zip(hw.model, hw.e_inc)]
save(hw.round(4), "T_pi5.csv")
idle = pd.read_csv(os.path.join(R, "pi5/energy_pi5_battery_60s_idle.csv"))
N["idle_w"] = [round(x, 3) for x in idle.battery_power_mean_w]
N["temp_c_range"] = [float(E.temp_before_c.min()), float(E.temp_after_c.max())]
N["throttled_flags"] = sorted(E.throttled_after.unique().tolist())
N["power_samples_per_block"] = [int(E.power_samples.min()), int(E.power_samples.max())]
N["latency_temp_max"] = float(L.temp_after.str.replace("'C", "").astype(float).max())

# ------------------------------------------------------------------ admissibility
TOL_MAP, TOL_REC = 0.02, 0.05
op = pc[pc.format.isin(FORMATS + ["fp32"]) & pc.set.isin(SETS)].copy()
f0 = op[op.format == "fp32"].set_index(["model", "seed", "set", "cls"])
op = op[op.format != "fp32"].copy()
op["rec_drop"] = [f0.loc[(m, sd, st, c), "img_recall_at_0.25"] - r for m, sd, st, c, r in
                  zip(op.model, op.seed, op.set, op.cls, op["img_recall_at_0.25"])]
op["fa_rise"] = [fa - f0.loc[(m, sd, st, c), "img_false_alarm_at_0.25"] for m, sd, st, c, fa in
                 zip(op.model, op.seed, op.set, op.cls, op["img_false_alarm_at_0.25"])]
op = op[op.img_present >= 30]  # classes with < 30 positive images are not judged
oc = op.groupby(["model", "set", "format", "cls"])[["rec_drop", "fa_rise"]].mean().reset_index()
worst = oc.loc[oc.groupby(["model", "set", "format"]).rec_drop.idxmax()]
adm = dmg[["model", "format", "set", "point_damage", "ci_low", "ci_high"]].merge(
    worst[["model", "set", "format", "cls", "rec_drop", "fa_rise"]], on=["model", "set", "format"])
adm = adm.merge(hw[["model", "format", "speedup", "energy_saving_abs"]], on=["model", "format"])
adm["ok_map"] = adm.point_damage <= TOL_MAP
adm["ok_recall"] = adm.rec_drop <= TOL_REC
adm["ok_speed"] = adm.speedup > 1
adm["admissible"] = adm.ok_map & adm.ok_recall & adm.ok_speed
adm = adm.rename(columns={"cls": "worst_class", "rec_drop": "worst_recall_drop",
                          "fa_rise": "worst_class_false_alarm_rise"})
save(adm.round(4), "T_admissible.csv")
fast = adm[adm.ok_speed]
choice = []
for m in MODELS:
    for tol in [(0.005, 0.02), (0.01, 0.05), (0.02, 0.05), (0.03, 0.10)]:
        cand = fast[fast.model == m].copy()
        ok = cand.groupby("format").apply(
            lambda d: bool(((d.point_damage <= tol[0]) & (d.worst_recall_drop <= tol[1])).all()),
            include_groups=False)
        good = [f for f in ok.index if ok[f]]
        best = max(good, key=lambda f: hw.set_index(["model", "format"]).loc[(m, f), "speedup"]) if good else "fp32"
        choice.append({"model": m, "map_tol": tol[0], "recall_tol": tol[1],
                       "formats_passing_all_three_sites": " ".join(sorted(good)) or "none",
                       "fastest_passing": best})
save(pd.DataFrame(choice), "T_tolerance_choice.csv")

# ------------------------------------------------------------------ shrink
sh = pd.read_csv(os.path.join(R, "step3/T5_shrink.csv"))
sh = sh[sh.level == "mAP50"]
sh["rel_up"] = sh.rel_damage_s050 > sh.rel_damage_full
q = sh[sh.format.isin(["spt", "spc", "spch"])]
N["shrink_cells_int8"] = int(len(q))
N["shrink_cells_rel_damage_up"] = int(q.rel_up.sum())
N["shrink_median_rel_full"] = float(q.rel_damage_full.median())
N["shrink_median_rel_s050"] = float(q.rel_damage_s050.median())
save(sh.round(4), "T_shrink.csv")
fps = fp.reset_index()
fps = fps[fps.set.isin(["test", "sabah", "bentong", "test_s050", "sabah_s050", "bentong_s050"])]
N["shrink_fp32_map"] = fps.groupby(["set"]).mAP50.mean().round(4).to_dict()

# ------------------------------------------------------------------ levels / contrast
rows = []
for f in sorted(os.listdir(os.path.join(R, "mechanism"))):
    m = re.match(r"levels_(yolo11[nsm])_s(\d)_(\w+)\.csv", f)
    if not m:
        continue
    d = pd.read_csv(os.path.join(R, "mechanism", f))
    d["model"], d["seed"], d["set"] = m.group(1), int(m.group(2)), m.group(3)
    rows.append(d)
lv = pd.concat(rows)
lv["size_bin"] = lv.groupby(["set"]).area_px.transform(
    lambda a: pd.qcut(a, 3, labels=["small", "medium", "large"]))  # area terciles within each site
agg = []
for P in ["P3", "P4", "P5"]:
    g = lv.groupby(["model", "size_bin"], observed=True).agg(
        boxes=("area_px", "size"),
        contrast_pt=(f"{P}_contrast_steps_pt", "median"),
        contrast_pc=(f"{P}_contrast_steps_pc", "median"),
        levels_pt=(f"{P}_levels_pt_median", "median"),
        levels_pc=(f"{P}_levels_pc_median", "median")).reset_index()
    g.insert(0, "level", P)
    agg.append(g)
lvt = pd.concat(agg)
save(lvt.round(2), "T_contrast.csv")
from scipy.stats import spearmanr
N["boxes_in_levels"] = int(len(lv))
N["spearman_area_vs_P3_contrast_pt"] = float(spearmanr(lv.area_px, lv.P3_contrast_steps_pt).statistic)

# ------------------------------------------------------------------ simulated quantisation
sq = []
for f in sorted(os.listdir(os.path.join(R, "mechanism"))):
    if f.startswith("simq_"):
        sq.append(pd.read_csv(os.path.join(R, "mechanism", f)))
sq = pd.concat(sq)
sq["model"] = sq.model.str.replace(r"_s\d$", "", regex=True).where(~sq.model.str.contains("_s"), sq.model)
sq["arch"] = sq.model.str.extract(r"(yolo11[nsm])", expand=False)
ref = sq[sq["mode"] == "fp32"].set_index(["model", "set"]).mAP50
sq = sq[sq["mode"] != "fp32"].copy()
sq["damage"] = [ref.loc[(m, st)] - v for m, st, v in zip(sq.model, sq.set, sq.mAP50)]
simt = sq.groupby(["arch", "mode", "set"]).damage.agg(["mean", "std"]).reset_index()
save(simt.round(4), "T_simq.csv")

# ------------------------------------------------------------------ operator exclusion
ox = pd.read_csv(os.path.join(R, "step4/op_exclusion_summary.csv"))
save(ox, "T_op_exclusion.csv")

# ------------------------------------------------------------------ contrasts
cd = pd.read_csv(os.path.join(R, "step4/cluster_bootstrap/contrast_domain.csv"))
cs = pd.read_csv(os.path.join(R, "step4/cluster_bootstrap/contrast_size.csv"))
save(cd[cd.format.isin(FORMATS)].round(4), "T_contrast_domain.csv")
save(cs[cs.format.isin(FORMATS)].round(4), "T_contrast_size.csv")

# ------------------------------------------------------------------ reproducibility
pv = pd.read_csv(os.path.join(R, "pi5/pi_vs_server.csv"))
N["pi_vs_server_max_map_diff"] = float(pv.abs_diff.max())
N["pi_vs_server_max_class_diff"] = float(pv.worst_class_AP50_diff.max())
cc = pd.read_csv(os.path.join(R, "step2/crosscheck_coco.csv"))
N["coco_crosscheck_max_diff"] = float(cc.max_abs_diff.max())
N["spt_full_map_max"] = float(s[s.format == "spt_full"].mAP50.max())

json.dump(N, open(os.path.join(OUT, "numbers.json"), "w"), indent=1, default=float)
print(json.dumps(N, indent=1, default=float))
print("written", OUT)
