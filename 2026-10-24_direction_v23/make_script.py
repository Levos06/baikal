"""Делает train_dir_v23.py: та же сеть направления, но на признаках v2.3 — основном наборе.

Зачем. Вся линия направления (включая мягкий фильтр с 2.5° в кате, кат-режим, блокировку σ и точку трека)
считалась на признаках v1, а они сломаны (AUDIT_FEATURES.md). Основным набором 24.10 назван v2.3, значит
линию надо перегнать на нём (Лев: «раз это основной набор, придётся все им перегонять»).

Что меняется против 2026-10-21_soft_filter_direction/train_direction.py:
- признаки хита: 21 признак v1 -> 26 признаков v2.3 (`featurize` из базы v2.3);
- признаки ребра: 12 признаков v1, считавшихся в НОРМИРОВАННЫХ единицах, -> 9 признаков v2.3 в физических.
  Поэтому отдельная добавка «физических рёбер» здесь исчезает: в v2.3 рёбра физические сами по себе,
  а невязка конуса |Δt| − d/c — линейная комбинация поданных dt и tof;
- класс петли, мастер-вершина и статистики берутся из базы v2.3 (`train_sn_v23`), чтобы веса сети
  сигнал/шум на v2.3 грузились в ядро без подгонки форм;
- старт с весов и фильтр хитов читаются из 2026-10-20_features_v23, а не из главы петель.

Полный граф берётся у базы v2.3 (`fc_edge_index_no_self`), а не у главы петель: мастер-вершина в нём есть
в обоих случаях, но в версии v1 остались петли i→i, а в v2.3 их убрали. Сначала я взял версию v1 — и
проверка показала, что вспомогательная голова на старте расходится с базой до |Δp| = 0.27, хотя веса
перенесены побитно: разным был именно граф. С графом базы расхождения нет.

Запуск на кластере: python3 make_script.py
"""
HERE = "/home/levos/experiments/2026-10-24_direction_v23"
SRC = "/home/levos/experiments/2026-10-21_soft_filter_direction/train_direction.py"
V23 = "/home/levos/experiments/2026-10-20_features_v23"

DOC = '''"""Направление нейтрино петлевой MPNN на признаках v2.3 (2026-10-24_direction_v23).

Копия 2026-10-21_soft_filter_direction/train_direction.py, переведённая с признаков v1 на v2.3 —
основной набор с 24.10. Признаки хита и ребра, класс петли, мастер-вершина и статистики берутся из базы
сигнал/шум на v2.3 (`2026-10-20_features_v23/train_sn_v23.py`), поэтому её веса грузятся в ядро как есть.
Рёбра в v2.3 уже в физических единицах, отдельной добавки физических признаков ребра здесь нет.

Всё остальное — как в исходнике: выход с мастер-вершины, потеря = угол в float64, усреднённая по проходам,
штраф на длину вектора, вспомогательная потеря сигнал/шум по хитам, голова log σ², мягкий фильтр хитов.
"""'''

IMPORTS = '''sys.path.insert(0, "/home/levos/experiments/2026-09-22_mpnn_loop_k4")
from train_loop import MediumDataset  # noqa: E402

sys.path.insert(0, "/home/levos/experiments/2026-10-20_features_v23")
import features_v23 as F2  # noqa: E402
from train_sn_v23 import (LoopedMPNN, HIDDEN, IN_DIM,  # noqa: E402
                          append_master_vertex, edge_feats, featurize)

V23_DIR = "/home/levos/experiments/2026-10-20_features_v23"'''

HEAD_CONST = '''DATA_DIR = "/home/levos/experiments/data_direction_nu"
TYPE_NAMES = {0: "nuatm", 1: "nue2"}
# физические масштабы нормированных t, x, y, z (norm_param исходного h5) и единицы для
# центрированных признаков: 100 нс и 30 м — одинаково по осям, порядок единицы
NORM_STD = torch.tensor([1385.5889, 40.128475, 39.014675, 154.53514])
CENTER_SCALE = torch.tensor([100.0, 30.0, 30.0, 30.0])
'''

MODEL_INIT = '''    def __init__(self, layers=2, loops=3, grad_ckpt=False, keep_input=False, in_ch=IN_DIM,
                 aux_hit=False, nll=False, fc="last", fc_period=0):
        # при nll голова даёт 4 числа: направление (3) и log σ² (1) — неуверенность события
        super().__init__(in_ch, 4 if nll else 3, layers=layers, loops=loops, grad_ckpt=grad_ckpt,
                         feedback="none", fc=fc, fc_period=fc_period, keep_input=keep_input)'''

FORWARD = '''    def forward(self, x_full, edge_index, num_real, batch_hits):
        ea = edge_feats(x_full, edge_index)
        # полный граф — ровно тот, на котором училась база v2.3 (с мастером, без петель i→i):
        # иначе перенесённые веса на старте считали бы не то же самое
        ei_fc = F2.fc_edge_index_no_self(batch_hits, num_real)
        ea_fc = edge_feats(x_full, ei_fc)'''

INIT_STATE_DOC = '''def init_state(model, sn):
    """Веса для старта с сети сигнал/шум на v2.3. Признаки у неё и у нас одни и те же, поэтому энкодер и
    ядро переносятся без подгонки форм; расходятся только головы. Голова сигнал/шум уходит во
    вспомогательную голову по хитам, своя голова направления остаётся инициализированной случайно.
    Лишние 4 входа (центрированные признаки) получают нулевые столбцы."""
    own = model.state_dict()
    for k, v in sn.items():
        if k.startswith("head."):
            if model.hit_head is not None:
                own["hit_" + k] = v.clone()
        elif k == "enc.0.weight" and own[k].shape != v.shape:
            w = torch.zeros_like(own[k]); w[:, :v.shape[1]] = v; own[k] = w
        elif k in own and own[k].shape == v.shape:
            own[k] = v.clone()
    return own'''

LOAD_SN = '''def load_signal_noise(tag, device, epoch=1800):
    """Обученная сеть сигнал/шум на признаках v2.3: конфигурация — из заголовка её лога."""
    import re
    hdr = open(f"{V23_DIR}/train_{tag}.log", encoding="utf-8").readline()
    g = lambda k, d="": (re.search(rf"{k}=(\\S+)", hdr) or [None, d])[1]  # noqa: E731
    assert g("feat") == "v2.3", f"{tag}: признаки не v2.3, а {g('feat')}"
    m = LoopedMPNN(IN_DIM, 2, layers=int(g("layers")), loops=int(g("loops")), fc=g("fc", "none"),
                   fc_period=int(g("fc_period", "0")), feedback=g("feedback", "none"),
                   keep_input=g("keep_input", "False") == "True")
    m.load_state_dict(torch.load(f"{V23_DIR}/checkpoints/{tag}_{epoch}.pt", map_location="cpu"))
    return m.to(device).eval()'''

s = open(SRC, encoding="utf-8").read()
s = DOC + s[s.index('"""', 3) + 3:]

# --- импорты и константы шапки
s = s.replace('''sys.path.insert(0, "/home/levos/experiments/2026-09-22_mpnn_loop_k4")
from train_loop import GeneralMPNNConvEdge, EDGE_DIM  # noqa: E402
from train_loop import (LoopedMPNN, MediumDataset, add_features_21_norm,  # noqa: E402
                        append_master_vertex, get_fc_edge_index_with_master,
                        geom_edge_attr_full, HIDDEN, STATS_PATH)''', IMPORTS, 1)
# физические рёбра: в v2.3 они и есть рёбра, отдельной функции больше нет
s = s[:s.index(HEAD_CONST)] + HEAD_CONST + s[s.index("\n\nclass DirDataset"):]

# --- модель
s = s.replace('''    def __init__(self, layers=2, loops=3, grad_ckpt=False, keep_input=False, in_ch=21, aux_hit=False,
                 nll=False, fc="last", fc_period=0, phys_edges=False):
        # при nll голова даёт 4 числа: направление (3) и log σ² (1) — неуверенность события
        super().__init__(in_ch, 4 if nll else 3, layers=layers, loops=loops, grad_ckpt=grad_ckpt,
                         feedback="none", fc=fc, fc_period=fc_period, keep_input=keep_input)
        self.phys_edges = phys_edges
        if phys_edges:   # слои ядра заново, с местом под 6 физических признаков рёбер
            self.core = nn.ModuleList([GeneralMPNNConvEdge(HIDDEN, HIDDEN, EDGE_DIM + PHYS_EDGE_DIM)
                                       for _ in range(layers)])''', MODEL_INIT, 1)
s = s.replace('''    def forward(self, x_full, edge_index, num_real, batch_hits):
        tzxy = x_full[:, 1:5].contiguous()
        ea = geom_edge_attr_full(tzxy, edge_index)
        ei_fc = get_fc_edge_index_with_master(batch_hits, num_real)
        ea_fc = geom_edge_attr_full(tzxy, ei_fc)
        if self.phys_edges:
            ea = torch.cat([ea, phys_edge_attr(tzxy, edge_index)], dim=1)
            ea_fc = torch.cat([ea_fc, phys_edge_attr(tzxy, ei_fc)], dim=1)''', FORWARD, 1)
s = s[:s.index("def init_state(model, sn):")] + INIT_STATE_DOC + \
    s[s.index("\n\n\ndef load_signal_noise"):]
s = s[:s.index("def load_signal_noise(tag, device, epoch=1800):")] + LOAD_SN + \
    s[s.index("\n\n\ndef filter_batch"):]

# --- признаки вместо v1 и выброшенные means/stds
s = s.replace("def filter_batch(fmodel, batch, device, means, stds, thr):",
              "def filter_batch(fmodel, batch, device, thr):", 1)
s = s.replace("        g = add_features_21_norm(batch.clone().to(device), means, stds)",
              "        g = featurize(batch.clone().to(device))", 1)
s = s.replace("def run_batch(model, batch, device, means, stds, centered=False):\n"
              "    batch = add_features_21_norm(batch.to(device, non_blocking=True), means, stds)",
              "def run_batch(model, batch, device, centered=False):\n"
              "    batch = featurize(batch.to(device, non_blocking=True))", 1)
s = s.replace("def evaluate(model, loader, device, means, stds, centered=False):",
              "def evaluate(model, loader, device, centered=False):", 1)
s = s.replace("            batch, res = run_batch(model, batch, device, means, stds, centered)",
              "            batch, res = run_batch(model, batch, device, centered)", 1)
s = s.replace("            fb, s_ = filter_batch(fmodel, b, device, means, stds, a.filter_thr)",
              "            fb, s_ = filter_batch(fmodel, b, device, a.filter_thr)", 1)
s = s.replace("            batch, _ = filter_batch(fmodel, batch, device, means, stds, a.filter_thr)",
              "            batch, _ = filter_batch(fmodel, batch, device, a.filter_thr)", 1)
s = s.replace("        batch, res = run_batch(model, batch, device, means, stds, a.centered)",
              "        batch, res = run_batch(model, batch, device, a.centered)", 1)
s = s.replace("            v = evaluate(model, val_loader, device, means, stds, a.centered)",
              "            v = evaluate(model, val_loader, device, a.centered)", 1)
s = s.replace('''    stats = torch.load(STATS_PATH, weights_only=True)
    means, stds = stats["means"].to(device), stats["stds"].to(device)
''', "", 1)

# --- аргументы, сборка модели, заголовок лога
s = s.replace('''    ap.add_argument("--phys-edges", action="store_true",
                    help="добавить 6 признаков рёбер в физических единицах (честный световой конус)")
''', "", 1)
s = s.replace('        hdr = open(f"/home/levos/experiments/2026-09-22_mpnn_loop_k4/train_{a.init_from}.log",',
              '        hdr = open(f"{V23_DIR}/train_{a.init_from}.log",', 1)
s = s.replace('''                          in_ch=25 if a.centered else 21, aux_hit=a.aux_hit > 0, nll=a.nll,
                          fc=fc, fc_period=fc_period, phys_edges=a.phys_edges).to(device)''',
              '''                          in_ch=IN_DIM + 4 if a.centered else IN_DIM,
                          aux_hit=a.aux_hit > 0, nll=a.nll, fc=fc, fc_period=fc_period).to(device)''', 1)
s = s.replace('f"init_from={a.init_from} lr_min={a.lr_min} clip={a.clip} nll={a.nll} phys_edges={a.phys_edges} seed={a.seed}\\n")',
              'f"init_from={a.init_from} lr_min={a.lr_min} clip={a.clip} nll={a.nll} "\n'
              '                f"feat=v2.3 seed={a.seed}\\n")', 1)
s = s.replace('ap.add_argument("--outdir", default="/home/levos/experiments/2026-10-13_direction_k4")',
              f'ap.add_argument("--outdir", default="{HERE}")', 1)

open(f"{HERE}/train_dir_v23.py", "w", encoding="utf-8").write(s)
import ast
ast.parse(s)
for must in ("featurize", "edge_feats", "IN_DIM", "feat=v2.3", "V23_DIR"):
    assert must in s, must
for gone in ("add_features_21_norm", "geom_edge_attr_full", "phys_edge", "STATS_PATH",
             "means, stds", "PHYS_EDGE_DIM", "2026-09-22_mpnn_loop_k4/train_",
             "get_fc_edge_index_with_master"):
    assert gone not in s, gone
print("train_dir_v23.py собран, строк:", s.count("\n") + 1)
