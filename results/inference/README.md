# Inferential statistics output

- `bootstrap_damage_95ci.csv`: image-level paired hierarchical-bootstrap 95% CIs, reported by model size, format, and domain/site.
- `interaction_format_by_domain.csv`: format × domain contrasts (Sabah/Bentong minus Peninsula test).
- `interaction_format_by_model_size.csv`: format × model-size contrasts (s/m minus n).
- `activation_damage_spearman_95ci.csv`: activation-level versus AP50-loss association with cluster-bootstrap 95% CI.
- `threshold_sensitivity_summary.csv`: accuracy-threshold sensitivity only. Pi5 latency/energy must be added before calling a setting deployment-admissible.
- `bootstrap_draws.npz`: raw bootstrap draws for reproducibility and figures.

Damage is defined as `mAP50(FP32) - mAP50(format)`, so a positive value means degradation.
