# Полная сверка ВСЕХ шардов val нового набора с исходным шардом и боковым файлом.
# Заведён 16.11 после того, как в сборке выборочная сверка (5 % шардов) не попала ни в один
# из восьми шардов val: длины сошлись на всех, но записанное обратно не читалось ни разу.
import glob, os, sys, numpy as np, torch
SRC = os.path.expanduser("~/experiments/data_direction_cutnet")
DST = os.path.expanduser("~/experiments/data_direction_cutnet_tres")
SIDE = os.path.expanduser("~/experiments/tres_side")
bad = 0; n_ev = n_hit = 0; mx = 0.0
for p in sorted(glob.glob(os.path.join(SRC, "val", "shard_*.pt"))):
    base = os.path.basename(p)
    old = torch.load(p, map_location="cpu", weights_only=False)
    new = torch.load(os.path.join(DST, "val", base), map_location="cpu", weights_only=False)
    arr = np.load(os.path.join(SIDE, "val", base.replace(".pt", ".npy")))
    assert len(old) == len(new), base
    off = 0
    for a, b in zip(old, new):
        n = int(a.x.shape[0])
        for f in ("x", "y", "lab", "n", "eid"):
            if not torch.equal(getattr(a, f), getattr(b, f)):
                print("РАСХОЖДЕНИЕ", base, f); bad += 1
        want = torch.from_numpy(arr[off:off + n].astype(np.float32))
        if b.tres.shape[0] != n:
            print("ДЛИНА tres", base); bad += 1
        else:
            d = float((b.tres - want).abs().max())
            mx = max(mx, d)
            if d > 0: print("ЗНАЧЕНИЯ tres", base, d); bad += 1
        off += n; n_ev += 1; n_hit += n
    assert off == len(arr), base
print(f"сверено шардов 8, событий {n_ev}, хитов {n_hit}, макс |Δtres| {mx:.3e}, расхождений {bad}")
sys.exit(1 if bad else 0)
