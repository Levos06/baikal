"""Делает train_dir_r0.py: копия train_direction.py плюс предсказание точки трека и второй член потери.

Поручение Ивана Вячеславовича 23.10: «трек — это направление и точка; сравнивать надо прямые, а не векторы
на сфере. Функция потерь будет состоять из двух членов: угловая и расстояние между треками, с коэффициентом,
который нужно подобрать».

Что добавлено (флаг --r0-weight, при 0 поведение исходника побитно):
- голова выдаёт ещё три числа — точку трека; она проецируется на плоскость, перпендикулярную предсказанному
  направлению (вдоль прямой точка не определена, и без проекции цель вырождена);
- метка — настоящая точка из Монте-Карло, переведённая в систему хитов (см. DATA.md, раздел «Точка трека»),
  берётся по eid события из r0_{split}.npz;
- второй член потери — наименьшее расстояние между истинной и предсказанной прямыми; при почти параллельных
  прямых формула вырождается, поэтому там берётся расстояние от предсказанной точки до истинной прямой.
Запуск на кластере: python3 make_script.py
"""
HERE = "/home/levos/experiments/2026-10-24_r0_loss"
SRC = "/home/levos/experiments/2026-10-21_soft_filter_direction/train_direction.py"

DOC = '''"""Копия 2026-10-21_soft_filter_direction/train_direction.py с предсказанием точки трека
(2026-10-24_r0_loss, поручение Ивана Вячеславовича 23.10).

Отличие от исходника — флаг --r0-weight λ: голова выдаёт дополнительно три числа (точку трека), и к потере
добавляется λ · d / 30 м, где d — наименьшее расстояние между истинной и предсказанной прямыми. При λ = 0
скрипт считает ровно то же, что исходник. Метки точки — r0_{split}.npz из 2026-10-24_track_point,
индексированы по eid; перевод в систему координат хитов описан в DATA.md.
"""'''

R0_CODE = '''R0_DIR = "/home/levos/experiments/2026-10-24_track_point"
R0_SCALE = 30.0          # м, тот же порядок, что у центрированных признаков


def load_r0(split):
    """Метки точки трека, индексированные по eid события (NaN там, где метки нет)."""
    d = np.load(f"{R0_DIR}/r0_{split}.npz")
    return torch.from_numpy(d["r0"].astype(np.float32))


def line_distance(p_pred, n_pred, p_true, n_true):
    """Наименьшее расстояние между двумя прямыми, метры. Для почти параллельных прямых формула
    |(Δp·[n×m])| / |n×m| вырождается, поэтому там берётся расстояние от точки до прямой."""
    dp = p_pred - p_true
    cr = torch.linalg.cross(n_pred, n_true, dim=1)
    nc = cr.norm(dim=1)
    skew = (dp * cr).abs().sum(1) / nc.clamp_min(1e-6)
    para = torch.linalg.cross(dp, n_true, dim=1).norm(dim=1) / n_true.norm(dim=1).clamp_min(1e-6)
    return torch.where(nc > 1e-3, skew, para)


def angle_rad(pred, target):'''

VAL_R0 = '''    val_events = fixed_val_set(a.val_size)
    r0_table = {"train": load_r0("train"), "val": load_r0("val")} if a.r0_weight > 0 else None
    fmodel = None'''

LOSS = '''        if a.r0_weight > 0:
            # точка трека: предсказание проецируется поперёк своего направления (вдоль прямой точка не
            # определена), метка — настоящая точка из Монте-Карло в системе координат хитов
            tgt = r0_table[split_of(batch)][batch.eid.cpu()].to(outs[-1].device)
            good = ~torch.isnan(tgt[:, 0])
            if good.any():
                nd = F.normalize(outs[-1][:, :3], dim=1)
                raw = outs[-1][:, -3:] * R0_SCALE
                p_pred = raw - (raw * nd).sum(1, keepdim=True) * nd
                d = line_distance(p_pred[good].double(), nd[good].double(),
                                  tgt[good].double(), batch.n[good].double())
                loss = loss + a.r0_weight * (d / R0_SCALE).mean()
        opt.zero_grad(set_to_none=True)'''

s = open(SRC, encoding="utf-8").read()
s = DOC + s[s.index('"""', 3) + 3:]
s = s.replace("def angle_rad(pred, target):", R0_CODE, 1)
s = s.replace('    ap.add_argument("--tag", default=None)',
              '    ap.add_argument("--r0-weight", type=float, default=0.0,\n'
              '                    help="вес второго члена потери: расстояние между прямыми (0 = выключен)")\n'
              '    ap.add_argument("--tag", default=None)', 1)
s = s.replace("    val_events = fixed_val_set(a.val_size)\n    fmodel = None", VAL_R0, 1)
s = s.replace("        opt.zero_grad(set_to_none=True)", LOSS, 1)
# голова: три числа на точку сверх направления и σ
s = s.replace("super().__init__(in_ch, 4 if nll else 3,",
              "super().__init__(in_ch, (4 if nll else 3) + (3 if predict_r0 else 0),", 1)
s = s.replace("                 nll=False, fc=\"last\", fc_period=0, phys_edges=False):",
              "                 nll=False, fc=\"last\", fc_period=0, phys_edges=False, predict_r0=False):", 1)
s = s.replace("                          fc=fc, fc_period=fc_period, phys_edges=a.phys_edges).to(device)",
              "                          fc=fc, fc_period=fc_period, phys_edges=a.phys_edges,\n"
              "                          predict_r0=a.r0_weight > 0).to(device)", 1)
s = s.replace('nll={a.nll} phys_edges={a.phys_edges} seed={a.seed}\\n")',
              'nll={a.nll} phys_edges={a.phys_edges} "\n'
              '                f"r0_weight={a.r0_weight} seed={a.seed}\\n")', 1)
s = s.replace("def main():", 'def split_of(batch):\n'
              '    """Батчи обучения идут из train, валидация — из val; различаем по флагу на батче."""\n'
              '    return "val" if getattr(batch, "is_val", False) else "train"\n\n\ndef main():', 1)
open(f"{HERE}/train_dir_r0.py", "w", encoding="utf-8").write(s)
import ast
ast.parse(s)
for must in ("line_distance", "--r0-weight", "predict_r0", "r0_weight={a.r0_weight}"):
    assert must in s, must
print("train_dir_r0.py собран, строк:", s.count("\n") + 1)
