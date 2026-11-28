"""Делает train_dir_cut.py из копии train_direction.py: добавляет флаг --cut (кат 8:2 по предсказаниям
сети сигнал/шум при ОБУЧЕНИИ и на валидации, хиты при этом не выбрасываются).

Повод — замечание Ивана Вячеславовича 23.10: каты должны накладываться при обучении, а не только на тесте;
и проверка, что с катами сеть учится с нуля, без старта с чужих весов и без фильтра.
Запуск на кластере: python3 make_script.py
"""
HERE = "/home/levos/experiments/2026-10-23_cut_training"
SRC = "/home/levos/experiments/2026-10-21_soft_filter_direction/train_direction.py"

DOC = '''"""Копия 2026-10-21_soft_filter_direction/train_direction.py для проверки Ивана Вячеславовича (23.10):
учится ли сеть направления С НУЛЯ, если обучать только на событиях, проходящих кат 8:2.

Он: «нужно перепроверить, что как только ты берёшь только события, проходящие кат 8_2, у тебя сети без
всяких ухищрений, без pre-filter и прочего начинают обучаться. Тот факт, что у тебя изначально сети не
обучались, подозрителен — скорее всего из-за того, что большинство событий такие, для которых восстановить
направление невозможно».

Отличие от исходника одно — флаг --cut: событие идёт в обучение и в валидацию, только если сеть сигнал/шум
нашла в нём больше 8 сигнальных хитов не меньше чем на двух гирляндах. Хиты при этом НЕ выбрасываются
(это не фильтр): сеть видит событие целиком.
"""'''

CUT_FN = '''def cut_batch(fmodel, batch, device, means, stds, thr=0.5):
    """Оставляет в батче только события ката 8:2 ПО ПРЕДСКАЗАНИЯМ сети сигнал/шум: больше 8 хитов
    с p > thr, и они не меньше чем на двух гирляндах. Сами хиты не трогаются."""
    with torch.no_grad():
        g = add_features_21_norm(batch.clone().to(device), means, stds)
        x_f, ei, bh, nr = append_master_vertex(g)
        p = F.softmax(fmodel(x_f, ei, nr, return_all=True, batch_hits=bh)[-1], dim=1)[:, 1].cpu()
    sel = p > thr
    out, seen = [], 0
    for i, d in enumerate(batch.to_data_list()):
        seen += 1
        k = sel[batch.ptr[i]:batch.ptr[i + 1]]
        if int(k.sum()) <= 8:
            continue
        x = d.x.numpy()
        st = np.round(x[:, 2] / 0.03).astype(int) * 1000 + np.round(x[:, 3] / 0.03).astype(int)
        if len(np.unique(st[k.numpy()])) < 2:
            continue
        out.append(d)
    return (Batch.from_data_list(out) if out else None), seen


def angle_rad(pred, target):'''

VAL_CUT = '''    val_events = fixed_val_set(a.val_size)
    cutmodel = load_signal_noise(a.cut_net, device) if a.cut else None
    if cutmodel is not None:          # тот же кат на валидации, иначе сравнивать не с чем
        kept = []
        for b in DataLoader(val_events, batch_size=a.batch, shuffle=False):
            cb, _ = cut_batch(cutmodel, b, device, means, stds)
            if cb is not None:
                kept.extend(cb.to_data_list())
        print(f"кат 8:2 по сети: на val оставлено событий {len(kept)}/{len(val_events)}", flush=True)
        val_events = [with_k_edges(d) for d in kept]
    fmodel = None'''

TRAIN_CUT = '''    for i, batch in enumerate(train_loader):
        if cutmodel is not None:
            batch, _ = cut_batch(cutmodel, batch, device, means, stds)
            if batch is None:
                continue
        if fmodel is not None:'''

s = open(SRC, encoding="utf-8").read()
s = DOC + s[s.index('"""', 3) + 3:]
s = s.replace("def angle_rad(pred, target):", CUT_FN, 1)
s = s.replace('    ap.add_argument("--tag", default=None)',
              '    ap.add_argument("--cut", action="store_true",\n'
              '                    help="учить только на событиях ката 8:2 по предсказаниям сети сигнал/шум")\n'
              '    ap.add_argument("--cut-net", default="fclast_L2_N3")\n'
              '    ap.add_argument("--tag", default=None)', 1)
s = s.replace("    val_events = fixed_val_set(a.val_size)\n    fmodel = None", VAL_CUT, 1)
s = s.replace("    for i, batch in enumerate(train_loader):\n        if fmodel is not None:", TRAIN_CUT, 1)
s = s.replace('f"init_from={a.init_from} lr_min={a.lr_min} clip={a.clip} nll={a.nll} '
              'phys_edges={a.phys_edges} seed={a.seed}\\n")',
              'f"init_from={a.init_from} lr_min={a.lr_min} clip={a.clip} nll={a.nll} "\n'
              '                f"phys_edges={a.phys_edges} cut={a.cut} seed={a.seed}\\n")', 1)
open(f"{HERE}/train_dir_cut.py", "w", encoding="utf-8").write(s)
import ast
ast.parse(s)
for must in ("def cut_batch", "--cut-net", "cutmodel is not None", "cut={a.cut}"):
    assert must in s, must
print("train_dir_cut.py собран, строк:", s.count("\n") + 1)
