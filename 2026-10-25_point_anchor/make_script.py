"""Делает train_dir_anchor.py: точка трека как поправка к центру масс, потеря — поперечный промах.

Почему прежний подход (`2026-10-24_r0_loss`) провалился — выяснено 25.10:
1. он предсказывал точку «с нуля» и давал 50.4 м, тогда как центр масс оставленных фильтром хитов даёт
   19.7 м (`2026-10-25_point_baseline`) — то есть сеть проигрывала одной строке кода втрое;
2. потеря меряла НАИМЕНЬШЕЕ РАССТОЯНИЕ МЕЖДУ ПРЯМЫМИ, а эта величина даёт скидку за перекос направления:
   одна и та же точка меряется как 13.4 м по ней и 19.7 м по поперечному промаху. То есть потерю было
   выгодно уменьшать, наклоняя направление, — и угол в прогонах действительно портился (2.5° → 3.6° → 8.5°).

Что меняется здесь — ровно две вещи:
- **якорь.** Голова предсказывает не точку, а поправку к центру масс хитов, которые видит сеть. Начальная
  точка отсчёта уже хорошая, и учить надо только остаток. Так устроено и у Плотникова: его папка называется
  `track_anchor`, а выход модели — `anchor_x/y/z` (`2026-10-25_plotnikov/MODEL_CARD.md`);
- **метрика.** Потеря — поперечный промах предсказанной точки до ИСТИННОЙ прямой: |(p − r0)×n| / |n|.
  У Плотникова дословно: «The point loss is the transverse distance to the true line; the along-line
  coordinate is not identifiable». Скидки за скос эта величина не даёт и с угловым членом не конкурирует.

Критерий, названный ДО прогона: побить центр масс по поперечному промаху — q50 19.7 м и, главное,
q90 38.7 м, — не потеряв в угле больше 0.1° против 2.5° у базового рецепта. У Плотникова выигрыш головы
точки над центром масс именно в хвосте (q90 24.4 против 37.9 м), а по медиане ничья, так что смотреть
надо на q90.

Запуск на кластере: python3 make_script.py
"""
HERE = "/home/levos/experiments/2026-10-25_point_anchor"
SRC = "/home/levos/experiments/2026-10-21_soft_filter_direction/train_direction.py"

DOC = '''"""Копия 2026-10-21_soft_filter_direction/train_direction.py с головой точки трека на якоре
(2026-10-25_point_anchor).

Флаг --anchor-weight λ: голова выдаёт дополнительно три числа — поправку к центру масс хитов, которые
видит сеть, — и к потере добавляется λ · промах / 30 м, где промах = |(p − r0_ист) × n_ист| / |n_ист|,
поперечное расстояние от предсказанной точки до истинной прямой. При λ = 0 скрипт считает ровно то же,
что исходник. Метки точки — r0_{split}.npz из 2026-10-24_track_point, индексированы по eid.
"""'''

ANCHOR_CODE = '''R0_DIR = "/home/levos/experiments/2026-10-24_track_point"
ANCHOR_SCALE = 30.0      # м: масштаб ПОПРАВКИ к якорю, не самой точки — поправка мала по построению
NORM_XYZ = torch.tensor([40.128475, 39.014675, 154.53514])


def load_r0(split):
    """Метки точки трека и направления, индексированные по eid события (NaN там, где метки нет)."""
    d = np.load(f"{R0_DIR}/r0_{split}.npz")
    return (torch.from_numpy(d["r0"].astype(np.float32)),
            torch.from_numpy(d["n"].astype(np.float32)))


def transverse_miss(p, r0, n):
    """Поперечный промах точки p до прямой (r0, n), метры.

    Это и есть метрика точки: вдоль прямой положение не определено, поэтому меряется только поперёк.
    В отличие от наименьшего расстояния между прямыми, скидки за перекос направления не даёт."""
    return torch.linalg.cross(p - r0, n, dim=1).norm(dim=1) / n.norm(dim=1).clamp_min(1e-9)


def angle_rad(pred, target):'''

VAL_ANCHOR = '''    val_events = fixed_val_set(a.val_size)
    r0_table = ({"train": load_r0("train"), "val": load_r0("val")} if a.anchor_weight > 0 else None)
    fmodel = None'''

LOSS = '''        if a.anchor_weight > 0:
            # якорь — центр масс хитов, которые видит сеть; голова предсказывает только поправку к нему
            tgt, ndir = r0_table["train"]
            t = tgt[batch.eid.cpu()].to(outs[-1].device)
            nt = ndir[batch.eid.cpu()].to(outs[-1].device)
            good = ~torch.isnan(t[:, 0])
            if good.any():
                p_pred = batch.anchor + outs[-1][:, -3:] * ANCHOR_SCALE
                miss = transverse_miss(p_pred[good].double(), t[good].double(), nt[good].double())
                loss = loss + a.anchor_weight * (miss / ANCHOR_SCALE).mean()
        opt.zero_grad(set_to_none=True)'''

ANCHOR_IN_RUN = '''def run_batch(model, batch, device, means, stds, centered=False):
    batch = batch.to(device, non_blocking=True)
    # якорь считается ДО построения признаков: там колонки x подменяются на признаки
    batch.anchor = scatter(batch.x[:, 2:5] * NORM_XYZ.to(device), batch.batch, dim=0, reduce="mean")
    batch = add_features_21_norm(batch, means, stds)'''

s = open(SRC, encoding="utf-8").read()
s = DOC + s[s.index('"""', 3) + 3:]
s = s.replace("def angle_rad(pred, target):", ANCHOR_CODE, 1)
s = s.replace('    ap.add_argument("--tag", default=None)',
              '    ap.add_argument("--anchor-weight", type=float, default=0.0,\n'
              '                    help="вес члена потери с точкой трека: поперечный промах (0 = выключен)")\n'
              '    ap.add_argument("--tag", default=None)', 1)
s = s.replace("    val_events = fixed_val_set(a.val_size)\n    fmodel = None", VAL_ANCHOR, 1)
s = s.replace('''def run_batch(model, batch, device, means, stds, centered=False):
    batch = add_features_21_norm(batch.to(device, non_blocking=True), means, stds)''', ANCHOR_IN_RUN, 1)
s = s.replace("        opt.zero_grad(set_to_none=True)", LOSS, 1)
s = s.replace("super().__init__(in_ch, 4 if nll else 3,",
              "super().__init__(in_ch, (4 if nll else 3) + (3 if predict_point else 0),", 1)
s = s.replace("                 nll=False, fc=\"last\", fc_period=0, phys_edges=False):",
              "                 nll=False, fc=\"last\", fc_period=0, phys_edges=False, predict_point=False):", 1)
s = s.replace("                          fc=fc, fc_period=fc_period, phys_edges=a.phys_edges).to(device)",
              "                          fc=fc, fc_period=fc_period, phys_edges=a.phys_edges,\n"
              "                          predict_point=a.anchor_weight > 0).to(device)", 1)
s = s.replace('nll={a.nll} phys_edges={a.phys_edges} seed={a.seed}\\n")',
              'nll={a.nll} phys_edges={a.phys_edges} "\n'
              '                f"anchor_weight={a.anchor_weight} seed={a.seed}\\n")', 1)
open(f"{HERE}/train_dir_anchor.py", "w", encoding="utf-8").write(s)
import ast
ast.parse(s)
for must in ("transverse_miss", "--anchor-weight", "predict_point", "batch.anchor",
             "anchor_weight={a.anchor_weight}"):
    assert must in s, must
assert "line_distance" not in s, "расстояние между прямыми не должно остаться"
print("train_dir_anchor.py собран, строк:", s.count("\n") + 1)
