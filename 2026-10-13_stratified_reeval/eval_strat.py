"""Инференс моделей сигнал/шум на стратифицированной выборке test; предсказания — на диск.

Чекпоинт — периодический на эпохе 1800 у всех моделей (не best: тот выбран максимумом по
шумной валидации, а у трёх прогонов вообще лежит за отсечкой 1947). Параметры модели — из
заголовка её же лога, веса грузятся строго: расхождение архитектуры роняет загрузку.
"""
import glob
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

LOOP = "/home/levos/experiments/2026-09-22_mpnn_loop_k4"
sys.path.insert(0, LOOP)
sys.path.insert(0, "/home/levos/experiments/2026-10-13_direction_k4")
from train_loop import LoopedMPNN, add_features_21_norm, append_master_vertex, STATS_PATH  # noqa
from train_direction import with_k_edges  # noqa: E402

DATA = "/home/levos/experiments/data_test_strat/test"
OUT = "/home/levos/experiments/2026-10-13_stratified_reeval/preds"
EPOCH = 1800
GROUPS = {
    "A_L2N3_fc": ["fclast_L2_N3", "fclast_L2_N3_seed1", "fclast_L2_N3_seed2"],
    "B_L3N3_fc": ["fclast_L3_N3", "fclast_L3_N3_seed1", "fclast_L3_N3_seed2"],
    "C_L2N3": ["loop_L2_N3", "loop_L2_N3_seed1", "loop_L2_N3_seed2"],
    "D_L6N1": ["ctrlB_L6_N1", "ctrlB_L6_N1_seed1", "ctrlB_L6_N1_seed2"],
}


def build_model(tag, dev):
    hdr = open(f"{LOOP}/train_{tag}.log", encoding="utf-8").readline()
    g = lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]  # noqa: E731
    m = LoopedMPNN(21, 2, layers=int(g("layers")), loops=int(g("loops")), fc=g("fc", "none"),
                   fc_period=int(g("fc_period", "0")), feedback=g("feedback", "none"),
                   keep_input=g("keep_input", "False") == "True").to(dev)
    m.load_state_dict(torch.load(f"{LOOP}/checkpoints/{tag}_{EPOCH}.pt", map_location=dev))
    return m.eval()


def main():
    dev = torch.device(os.environ.get("EVAL_DEV", "cuda:0"))
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MEMFRAC", "1.0")), dev)
    os.makedirs(OUT, exist_ok=True)
    stats = torch.load(STATS_PATH, weights_only=True)
    means, stds = stats["means"].to(dev), stats["stds"].to(dev)
    events = []
    for p in sorted(glob.glob(f"{DATA}/*.pt")):
        events.extend(torch.load(p, weights_only=False))
    events = [with_k_edges(e) for e in events]
    print(f"событий {len(events)}", flush=True)
    meta_path = f"{OUT}/_meta.npz"
    for tags in GROUPS.values():
        for tag in tags:
            path = f"{OUT}/{tag}.npz"
            if os.path.exists(path):
                print(f"{tag}: уже есть", flush=True)
                continue
            model = build_model(tag, dev)
            probs, ys, typs, evs, eids = [], [], [], [], []
            base = 0
            with torch.no_grad():
                for b in DataLoader(events, batch_size=int(os.environ.get("EVAL_BATCH", "32")), shuffle=False):
                    b = add_features_21_norm(b.to(dev), means, stds)
                    x_f, ei_f, b_h, n_r = append_master_vertex(b)
                    outs = model(x_f, ei_f, n_r, return_all=True, batch_hits=b_h)
                    probs.append(F.softmax(outs[-1], dim=1)[:, 1].float().cpu().numpy())
                    ys.append(b.y.cpu().numpy())
                    typs.append(b.typ[b.batch].cpu().numpy())
                    evs.append((base + b.batch).cpu().numpy())
                    eids.append(b.eid.cpu().numpy())
                    base += b.num_graphs
            meta = dict(y=np.concatenate(ys).astype(np.int8), typ=np.concatenate(typs).astype(np.int8),
                        ev=np.concatenate(evs).astype(np.int32), eid=np.concatenate(eids))
            if not os.path.exists(meta_path):
                np.savez(meta_path, **meta)
            else:   # разметка и порядок хитов обязаны совпасть у всех моделей
                old = np.load(meta_path)
                assert all(np.array_equal(old[k], meta[k]) for k in ("y", "typ", "ev")), tag
            np.savez(path, p=np.concatenate(probs))
            print(f"{tag}: сохранено, хитов {len(meta['y'])}", flush=True)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
