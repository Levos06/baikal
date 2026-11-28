#!/usr/bin/env python3
"""Сборка train_dir_tp_tres.py из ПОБИТОВОЙ копии скрипта главы точек (train_dir_tp_k3.py).

Заказ: Лев 17.11.2026 — «На свободной карте надо tres с головой точки с трехточечной потерей,
согласен?». Согласен; восполнение дыры, названной им же в тот день: 16.11 Tres был поставлен на
рецепт БЕЗ головы точки, и про «точка + Tres» мы не знали ничего.

База — `train_dir_tp_k3.py` (md5 365fd90e293bd666e07a8f53ba4eb49e), то есть ровно тот скрипт,
которым получена лучшая сеть проекта `tp_tr_s0` = 1.083° / 0.935 м. ЕДИНСТВЕННОЕ содержательное
добавление — голова Tres и её кусочная потеря, перенесённые дословно из
`2026-11-16_tres_aux/train_dir_tres.py`. Партнёр по сравнению — `tp_tr_s0`, тот же рецепт, то же
зерно, та же карта Ada-7daf.

Голова Tres создаётся ПОСЛЕ головы sigma, то есть последней из всех: тогда веса каждого прежнего
модуля тянутся из того же потока случайных чисел и в том же порядке, что у `tp_tr_s0`
(довод и тест тождества — 2026-11-07_sigma_block).

Каждая замена утверждается: если источник изменится, сборка упадёт, а не соберёт тихо не то.
"""
import hashlib, sys

SRC, DST = "src_train_dir_tp_k3.py", "train_dir_tp_tres.py"
src = open(SRC).read()
print("md5 источника:", hashlib.md5(src.encode()).hexdigest())
assert hashlib.md5(src.encode()).hexdigest() == "365fd90e293bd666e07a8f53ba4eb49e", "источник не тот"

EDITS = []

# ---- 1. шапка файла ------------------------------------------------------------------------
EDITS.append((
    '"""Направление на признаках v2.3, обучение по кат-шардам (2026-10-28_input_v23).',
    '"""Направление + точка трека + Tres как вторая вспомогательная задача (заказ Льва 17.11.2026).\n'
    '\n'
    'Побитовая копия train_dir_tp_k3.py (прогон tp_tr_s0 = 1.083° / 0.935 м) с ОДНИМ содержательным\n'
    'добавлением: поголовная голова, предсказывающая время запаздывания хита t_res, и кусочная потеря\n'
    'к ней — линейная до tau, дальше логарифмическая, стык гладкий, «десятка перенормирована в\n'
    'единичку» (просьба Ивана Вячеславовича 13.11). Голова и потеря перенесены дословно из\n'
    '2026-11-16_tres_aux/train_dir_tres.py, где эта задача дала 0.05° на рецепте без головы точки.\n'
    '\n'
    'Голова Tres создаётся ПОСЛЕ головы sigma, последней из всех — тогда веса пути направления и\n'
    'головы точки тянутся из того же потока случайных чисел и в том же порядке, что у tp_tr_s0.\n'
    '\n'
    'Член Tres добавляется к потере ПОСЛЕ строки `logged = loss`, как и член sigma: тогда столбец\n'
    'T_Loss журнала остаётся сравнимым с tp_tr_s0, а градиент слагаемого всё равно идёт в ствол\n'
    '(в отличие от sigma, вход которой отсечён, — здесь отсечения нет, в этом и смысл задачи).\n'
    '\n'
    'Исходная шапка копии:\n'
    'Направление на признаках v2.3, обучение по кат-шардам (2026-10-28_input_v23).'))

# ---- 2. ключ конструктора ------------------------------------------------------------------
EDITS.append((
    "                 aux_hit=False, nll=False, fc=\"last\", fc_period=0, predict_point=False,\n"
    "                 sig_block=False):",
    "                 aux_hit=False, nll=False, fc=\"last\", fc_period=0, predict_point=False,\n"
    "                 sig_block=False, tres=False):"))

# ---- 3. голова Tres — ПОСЛЕДНЕЙ, после головы sigma ----------------------------------------
EDITS.append((
    """        self.sig_head = (nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(),
                                       nn.Linear(512, 256), nn.GELU(),
                                       nn.Linear(256, 1)) if sig_block else None)""",
    """        self.sig_head = (nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(),
                                       nn.Linear(512, 256), nn.GELU(),
                                       nn.Linear(256, 1)) if sig_block else None)
        # голова Tres: та же форма, что у головы сигнал/шум, но один выход — время запаздывания
        # хита в НАНОСЕКУНДАХ. Создаётся ПОСЛЕ головы sigma, то есть последней из всех: тогда веса
        # пути направления и головы точки совпадают с tp_tr_s0 при том же зерне.
        self.tres_head = (nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(), nn.Linear(512, 256),
                                        nn.GELU(), nn.Linear(256, 1)) if tres else None)"""))

# ---- 4. forward: накопитель и выход --------------------------------------------------------
EDITS.append(("        outs, hit_outs, sig_outs = [], [], []",
              "        outs, hit_outs, sig_outs, tres_outs = [], [], [], []"))
EDITS.append((
    """                sig_outs.append(self.sig_head(h[num_real:].detach()))
        if self.sig_head is not None:
            return outs, hit_outs or None, sig_outs""",
    """                sig_outs.append(self.sig_head(h[num_real:].detach()))
            if self.tres_head is not None:
                # отсечения НЕТ: градиент этой задачи обязан идти в кодировщик и ядро — в этом смысл
                tres_outs.append(self.tres_head(h[:num_real]))
        if self.tres_head is not None:
            # четвёрка: место 2 по-прежнему sig_outs, поэтому все прежние обращения res[2] целы
            return outs, hit_outs or None, sig_outs or None, tres_outs
        if self.sig_head is not None:
            return outs, hit_outs or None, sig_outs"""))

# ---- 5. фильтр: вместе с хитами режется и их t_res ------------------------------------------
EDITS.append((
    "        d.x, d.y, d.lab = d.x[k], d.y[k], d.lab[k]",
    """        # ВАЖНО: t_res — признак хита, и при отборе хитов он обязан резаться вместе с ними,
        # иначе длины разойдутся и потеря считалась бы по чужим хитам
        d.x, d.y, d.lab, d.tres = d.x[k], d.y[k], d.lab[k], d.tres[k]"""))

# ---- 6. сама кусочная потеря (дословно из 2026-11-16_tres_aux) ------------------------------
EDITS.append((
    "def angle_rad(pred, target):",
    '''def tres_piecewise(err, tau):
    """Кусочная ошибка Ивана Вячеславовича: линейная до tau, дальше логарифмическая, стык гладкий.

    u = |err| / tau;  f(u) = u при u <= 1 и 1 + log(u) при u > 1.
    Непрерывна в стыке (оба куска дают 1) и имеет непрерывную производную (слева 1, справа 1/u = 1).
    Деление на tau — это и есть «десятку перенормировать в единичку»: при tau = 10 нс ошибка в 10 нс
    даёт ровно 1. Проверки тождеств этой функции — 2026-11-16_tres_aux/NOTES.md.
    """
    u = err.abs() / tau
    return torch.where(u <= 1.0, u, 1.0 + torch.log(u.clamp_min(1e-12)))


def angle_rad(pred, target):'''))

# ---- 7. оценка: накопители и метрики Tres ---------------------------------------------------
EDITS.append((
    "def evaluate(model, loader, device, centered=False, nll=False, r0_table=None):\n"
    "    model.eval()\n"
    "    errs_per_pass, typ, w, losses, logs2 = None, [], [], [], []\n"
    "    miss_all, dist_all, pset_all, disc_all = [], [], [], []",
    "def evaluate(model, loader, device, centered=False, nll=False, r0_table=None, tres_tau=10.0):\n"
    "    model.eval()\n"
    "    errs_per_pass, typ, w, losses, logs2 = None, [], [], [], []\n"
    "    miss_all, dist_all, pset_all, disc_all = [], [], [], []\n"
    "    tres_err, tres_err_sig, tres_loss = [], [], []"))
EDITS.append((
    """            sig_outs = res[2] if isinstance(res, tuple) and len(res) > 2 else None
            angs = [angle_rad(o[:, :3], batch.n) for o in outs]""",
    """            sig_outs = res[2] if isinstance(res, tuple) and len(res) > 2 else None
            tr_outs = res[3] if isinstance(res, tuple) and len(res) > 3 else None
            if tr_outs is not None:
                err = (tr_outs[-1][:, 0].double() - batch.tres.to(outs[-1].device).double()).abs()
                tres_err.append(err.cpu().numpy())
                tres_err_sig.append(err[batch.y == 1].cpu().numpy())
                tres_loss.append(float(tres_piecewise(err, tres_tau).mean()))
            angs = [angle_rad(o[:, :3], batch.n) for o in outs]"""))
EDITS.append((
    """        # медиана скидки за поворот, проценты: 0 значит «перекос ничего не выгадывает»
        "disc50": (float(np.median(np.concatenate(disc_all))) if disc_all else float("nan")),
    }""",
    """        # медиана скидки за поворот, проценты: 0 значит «перекос ничего не выгадывает»
        "disc50": (float(np.median(np.concatenate(disc_all))) if disc_all else float("nan")),
        # Tres: медиана |предсказание − правда| в нс по ОСТАВЛЕННЫМ фильтром хитам и отдельно по
        # тем из них, что истинно сигнальные (чистота отбора 0.98)
        "tres_med": float(np.median(np.concatenate(tres_err))) if tres_err else float("nan"),
        "tres_med_sig": (float(np.median(np.concatenate(tres_err_sig)))
                         if tres_err_sig and len(np.concatenate(tres_err_sig)) else float("nan")),
        "tres_loss": float(np.mean(tres_loss)) if tres_loss else float("nan"),
    }"""))

# ---- 8. ключи ------------------------------------------------------------------------------
EDITS.append((
    """    ap.add_argument("--point-weight", type=float, default=0.0,""",
    """    ap.add_argument("--tres-weight", type=float, default=0.0,
                    help="вес вспомогательной потери Tres по хитам (0 = выключена)")
    ap.add_argument("--tres-tau", type=float, default=10.0,
                    help="стык кусочной ошибки Tres в нс: до tau линейно, дальше логарифм")
    ap.add_argument("--point-weight", type=float, default=0.0,"""))

# ---- 9. создание модели --------------------------------------------------------------------
EDITS.append((
    "                          predict_point=a.point_weight > 0,\n"
    "                          sig_block=a.sig_block).to(device)",
    "                          predict_point=a.point_weight > 0,\n"
    "                          sig_block=a.sig_block, tres=a.tres_weight > 0).to(device)"))

# ---- 10. перенос весов: голова Tres в чекпойнте переноса отсутствует ------------------------
EDITS.append((
    """        missing = [k for k in own if k not in carried]
        assert not missing, f"остались незаполненные веса: {missing}\"""",
    """        missing = [k for k in own if k not in carried]
        # Голова Tres новая, в чекпойнте переноса её нет — ей остаётся собственная случайная
        # инициализация. Утверждается, что не хватает РОВНО её: если когда-нибудь не хватит чего-то
        # ещё, прогон упадёт здесь, а не доучится молча с частью весов.
        assert all(k.startswith("tres_head.") for k in missing), \\
            f"не хватает не только головы Tres: {[k for k in missing if not k.startswith('tres_head.')]}"
        for k in missing:
            carried[k] = own[k]
        if missing:
            print(f"голова Tres новая, ключей {len(missing)}", flush=True)"""))

# ---- 11. бухгалтерия: шапка и столбцы журнала ------------------------------------------------
EDITS.append((
    '                f"point_mode=anchor_pointset_k3 sig_block={a.sig_block} sig_w={a.sig_w} "\n'
    '                f"seed={a.seed}\\n")',
    '                f"point_mode=anchor_pointset_k3 sig_block={a.sig_block} sig_w={a.sig_w} "\n'
    '                f"tres_w={a.tres_weight} tres_tau={a.tres_tau} "\n'
    '                f"seed={a.seed}\\n")'))
EDITS.append((
    '                " | Между_прямыми68_м | Трёхточка50_м | Скидка50_%\\n")',
    '                " | Между_прямыми68_м | Трёхточка50_м | Скидка50_%"\n'
    '                " | Tres_медиана_нс | Tres_медиана_сигнал_нс | Tres_потеря\\n")'))

# ---- 12. обучающий цикл: распаковка ----------------------------------------------------------
EDITS.append((
    """        if isinstance(res, tuple) and len(res) > 2:
            outs, hit_outs, sig_outs = res
        elif isinstance(res, tuple):
            (outs, hit_outs), sig_outs = res, None
        else:
            outs, hit_outs, sig_outs = res, None, None""",
    """        if isinstance(res, tuple) and len(res) > 3:
            outs, hit_outs, sig_outs, tres_outs = res
        elif isinstance(res, tuple) and len(res) > 2:
            (outs, hit_outs, sig_outs), tres_outs = res, None
        elif isinstance(res, tuple):
            (outs, hit_outs), sig_outs, tres_outs = res, None, None
        else:
            outs, hit_outs, sig_outs, tres_outs = res, None, None, None"""))

# ---- 13. слагаемое Tres: после logged, чтобы T_Loss остался сравнимым с tp_tr_s0 -------------
EDITS.append((
    """        # в журнал идёт потеря БЕЗ члена sigma: тогда столбец T_Loss сравним с прогонами без головы
        logged = loss""",
    """        # в журнал идёт потеря БЕЗ члена sigma: тогда столбец T_Loss сравним с прогонами без головы
        logged = loss
        if tres_outs is not None:
            # Вспомогательная задача Ивана Вячеславовича: предсказать t_res каждого ОСТАВЛЕННОГО
            # фильтром хита. Усреднение по проходам петли — как у потери сигнал/шум. Вес 1 по
            # правилу Льва от 13.11: слагаемые складываются с единичными весами, если не сказано иное.
            # Стоит ПОСЛЕ logged намеренно: T_Loss остаётся сравнимым с tp_tr_s0, а градиент идёт
            # в ствол в полную силу — вход головы, в отличие от sigma, не отсечён.
            tt = batch.tres.to(outs[-1].device).double()
            loss = loss + a.tres_weight * torch.stack(
                [tres_piecewise(o[:, 0].double() - tt, a.tres_tau).mean() for o in tres_outs]).mean()"""))

# ---- 14. вызов оценки и хвост строки журнала -------------------------------------------------
EDITS.append((
    """            v = evaluate(model, val_loader, device, a.centered, nll=a.nll,
                         r0_table=(r0_table['val'] if r0_table is not None else None))""",
    """            v = evaluate(model, val_loader, device, a.centered, nll=a.nll,
                         r0_table=(r0_table['val'] if r0_table is not None else None),
                         tres_tau=a.tres_tau)"""))
EDITS.append((
    """                    + f" | {v['disc50']:.2f}")""",
    """                    + f" | {v['disc50']:.2f}"
                    + f" | {v['tres_med']:.3f} | {v['tres_med_sig']:.3f} | {v['tres_loss']:.4f}")"""))

out = src
for i, (old, new) in enumerate(EDITS, 1):
    n = out.count(old)
    if n != 1:
        sys.exit(f"ЗАМЕНА {i}: найдено {n} вхождений, нужно ровно одно:\n{old[:200]}")
    out = out.replace(old, new)
open(DST, "w").write(out)
print(f"замен сделано: {len(EDITS)}")
print("md5 результата:", hashlib.md5(out.encode()).hexdigest())
