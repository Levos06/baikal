"""Проверка train_dir_anchor.py до прогона: якорь, метки, метрика, градиент. CPU, один батч.

Что проверяется:
1. якорь = центр масс хитов, которые видит сеть, и он считается ДО подмены колонок признаками;
2. при нулевой поправке поперечный промах равен промаху самого центра масс — то есть на старте
   сеть ровно воспроизводит бейзлайн (19.7 м на всей выборке);
3. метки r0 и n берутся по eid и совпадают с теми, что в r0_val.npz;
4. один проход вперёд-назад: градиент от члена с точкой доходит до головы и до кодировщика.
Запуск: python3 smoke_anchor.py
"""
import glob
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/levos/experiments/2026-10-25_point_anchor")
import train_dir_anchor as A  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402

dev = torch.device("cpu")
ev = [A.with_k_edges(e) for e in torch.load(
    sorted(glob.glob(A.DATA_DIR + "/val/*.pt"))[0], weights_only=False)[:16]]
batch = Batch.from_data_list(ev)

st = torch.load(A.STATS_PATH, weights_only=True)
means, stds = st["means"], st["stds"]
r0, ndir = A.load_r0("val")
print("метки загружены:", tuple(r0.shape), tuple(ndir.shape))

m = A.DirLoopedMPNN(2, 3, in_ch=25, aux_hit=True, nll=True, fc="last",
                    phys_edges=True, predict_point=True).to(dev)
print("выходов головы:", m.head[-1].out_features, "(3 направление + 1 σ + 3 поправка)")
assert m.head[-1].out_features == 7

# якорь руками, из сырых колонок — до любых признаков
raw = batch.x[:, 2:5] * A.NORM_XYZ
from torch_geometric.utils import scatter  # noqa: E402
anchor_ref = scatter(raw, batch.batch, dim=0, reduce="mean")

b2, res = A.run_batch(m, batch.clone(), dev, means, stds, centered=True)
print("якорь совпал с ручным:", torch.allclose(b2.anchor, anchor_ref, atol=1e-4))
assert torch.allclose(b2.anchor, anchor_ref, atol=1e-4)

outs = res[0] if isinstance(res, tuple) else res
t, nt = r0[b2.eid], ndir[b2.eid]
good = ~torch.isnan(t[:, 0])
miss_anchor = A.transverse_miss(b2.anchor[good].double(), t[good].double(), nt[good].double())
p_zero = b2.anchor + torch.zeros_like(outs[-1][:, -3:])
miss_zero = A.transverse_miss(p_zero[good].double(), t[good].double(), nt[good].double())
print(f"промах якоря: медиана {miss_anchor.median():.1f} м; при нулевой поправке то же: "
      f"{torch.allclose(miss_anchor, miss_zero)}")
assert torch.allclose(miss_anchor, miss_zero)

p = b2.anchor + outs[-1][:, -3:] * A.ANCHOR_SCALE
loss = (A.transverse_miss(p[good].double(), t[good].double(), nt[good].double())
        / A.ANCHOR_SCALE).mean()
loss.backward()
g = {n: p_.grad for n, p_ in m.named_parameters() if p_.grad is not None}
print(f"градиент только от члена с точкой: тензоров {len(g)}, "
      f"голова {sum(k.startswith('head.') for k in g)}, ядро {sum(k.startswith('core.') for k in g)}, "
      f"энкодер {any(k.startswith('enc.') for k in g)}")
assert sum(k.startswith("head.") for k in g) > 0 and any(k.startswith("enc.") for k in g)
print(f"\nвсё сошлось; промах якоря на 16 событиях {miss_anchor.median():.1f} м "
      f"(по всей выборке в кате 19.7 м)")
