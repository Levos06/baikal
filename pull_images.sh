#!/usr/bin/env bash
#
# pull_images.sh — подтягивает все картинки, на которые ссылается отчёт/дневник,
# с сервера в локальное зеркало по тем же относительным путям.
#
# Только чтение с сервера (rsync без --delete, сервер не изменяется).
#
# Использование:
#   bash pull_images.sh
#
# При необходимости поменяйте REMOTE_HOST / REMOTE_BASE ниже.

set -uo pipefail

REMOTE_HOST="baikal"                 # ssh-алиас из ~/.ssh/config
REMOTE_BASE="/home/levos/experiments" # где на сервере лежат папки экспериментов
LOCAL_BASE="$(cd "$(dirname "$0")" && pwd)"  # = папка этого скрипта (локальное зеркало)

# Список относительных путей картинок (как они указаны в отчёте и WALKTHROUGH.md)
IMAGES=(
  "2026-02-03_gcn_temporal_k2/plots/training_metrics.png"
  "2026-03-07_investigation_of_2026-02-28_results/adj_matrices/event_0_comparison.png"
  "2026-03-07_investigation_of_2026-02-28_results/adj_matrices/event_1_comparison.png"
  "2026-03-07_investigation_of_2026-02-28_results/adj_matrices/event_2_comparison.png"
  "2026-03-07_investigation_of_2026-02-28_results/plots/training_metrics_k4.png"
  "2026-03-07_investigation_of_2026-02-28_results/plots/training_metrics_k2.png"
  "2026-03-07_investigation_of_2026-02-28_results/plots/metrics_large_v2.png"
  "2026-03-07_investigation_of_2026-02-28_results/plots/metrics_overfit.png"
  "2026-03-08_capacity_expansion/plots/metrics_capacity.png"
  "2026-03-08_deep_wide_model/plots/metrics_deep_wide_v2.png"
  "2026-03-08_deep_wide_model/plots/metrics_deep_wide_v3.png"
  "2026-03-11_tres_feature/plots/metrics_tres.png"
  "2026-03-11_extended_features/plots/metrics_extended.png"
  "2026-03-12_12_features/plots/metrics_13feat.png"
  "2026-03-12_causal_graph/adj_matrices/event_0_comparison.png"
  "2026-03-12_causal_graph_v2/adj_matrices/event_0_adj_v2.png"
  "2026-03-13_causal_window_study/plots/study_progress.png"
  "2026-03-15_gcn_k2_back_to_basics/plots/metrics_k2_basics.png"
  "2026-03-28_extended_21features/plots/deep_importance_21.png"
  "2026-03-28_extended_21features/plots/importance_best_comparison.png"
  "2026-03-31_gat_marathon/plots/training_progress.png"
  "2026-04-01_gat_baselines_res_study/plots/oversmoothing_test.png"
  "2026-04-01_gat_baselines_res_study/plots/oversmoothing_test_1000.png"
  "2026-04-01_gat_baselines_res_study/plots/oversmoothing_evolution_combined.png"
  "2026-04-02_gat_mechanisms_study/plots/attention_comparison.png"
  "2026-04-03_gat_wide_last_layer/training_plot.png"
  "2026-05-05_general_mpnn_k4/pr_curve.png"
  "2026-05-11_general_mpnn_cos_sim_beta05_k4/figures/adjacency_heatmaps_val_events.png"
  "plots/representations_cos_sim_epoch_100.png"
  "plots/representations_cos_sim_epoch_500.png"
  "plots/representations_cos_sim_epoch_1000.png"
  "plots/rewiring_evolution/CosSim_Beta07.png"
)

echo "Локальное зеркало : $LOCAL_BASE"
echo "Сервер           : $REMOTE_HOST:$REMOTE_BASE"
echo "Картинок к загрузке: ${#IMAGES[@]}"
echo

ok=0; miss=0
for rel in "${IMAGES[@]}"; do
  dst="$LOCAL_BASE/$rel"
  mkdir -p "$(dirname "$dst")"
  if rsync -az "$REMOTE_HOST:$REMOTE_BASE/$rel" "$dst" 2>/tmp/pull_err; then
    if [ -f "$dst" ]; then echo "OK   $rel"; ok=$((ok+1)); else echo "MISS $rel (нет на сервере)"; miss=$((miss+1)); fi
  else
    echo "FAIL $rel : $(tr -d '\n' </tmp/pull_err)"; miss=$((miss+1))
  fi
done

echo
echo "Готово: загружено $ok, пропущено/ошибок $miss."
echo "Если что-то не нашлось — проверьте REMOTE_BASE (сейчас: $REMOTE_BASE)."
