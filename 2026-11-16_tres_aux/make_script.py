#!/usr/bin/env python3
"""Сборка train_dir_tres.py из ПОБИТОВОЙ копии скрипта ступени 11 (контроль без головы точки).

Почему именно он: вопрос Ивана Вячеславовича — «если заставить сеть предсказывать Tres, улучшится ли
угловое разрешение». Партнёр по сравнению должен отличаться ровно на это слагаемое, а у нас есть
`lad_trc_s0/s1` = 1.187 / 1.192° — тот же рецепт, четверной бюджет, ДВА зерна, то есть известен и
разброс. Поэтому база — `train_dir_lad.py` (md5 4d15bafbd08827057b95cb257aa7194a), а не скрипт главы
точки: иначе в одном прогоне мешались бы две вспомогательные задачи.

Каждая замена утверждается: если источник изменится, сборка упадёт, а не соберёт тихо не то.
"""
import hashlib, sys

SRC, DST = "src_train_dir_lad.py", "train_dir_tres.py"
src = open(SRC).read()
print("md5 источника:", hashlib.md5(src.encode()).hexdigest())

EDITS = []

# ---- 1. шапка файла -----------------------------------------------------------------------
EDITS.append((
    '"""Направление на признаках v2.3, обучение по кат-шардам (2026-10-28_input_v23).',
    '"""Направление + предсказание Tres как вспомогательная задача (просьба Ивана Вячеславовича 13.11).\n'
    '\n'
    'Побитовая копия train_dir_lad.py (ступень 11) с ОДНИМ содержательным добавлением: поголовная\n'
    'голова, предсказывающая время запаздывания хита t_res, и кусочная потеря к ней — линейная до\n'
    'tau, дальше логарифмическая, стык гладкий, «десятка перенормирована в единицу» (деление на tau).\n'
    'Слова Ивана Вячеславовича 13.11: «тебе нужно предсказывать его кусочно: до 10 нс или 20 нс\n'
    'использовать линейную функцию ошибки, при больших делать логарифмическую ошибку. И сшивать их\n'
    'непрерывно… И при этом десятку можно перенормировать в единичку для правильного масштаба».\n'
    '\n'
    'Голова tres создаётся ПОСЛЕ всех остальных модулей — тогда веса пути направления тянутся из того\n'
    'же потока случайных чисел и в том же порядке, что у контроля без неё (довод и проверка —\n'
    '2026-11-07_sigma_block).\n'
    '\n'
    'Исходная шапка копии:\n'
    'Направление на признаках v2.3, обучение по кат-шардам (2026-10-28_input_v23).'))

# ---- 2. голова ----------------------------------------------------------------------------
EDITS.append((
    "                 aux_hit=False, nll=False, fc=\"last\", fc_period=0):",
    "                 aux_hit=False, nll=False, fc=\"last\", fc_period=0, tres=False):"))
EDITS.append((
    """        self.hit_head = (nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(), nn.Linear(512, 256),
                                       nn.GELU(), nn.Linear(256, 2)) if aux_hit else None)""",
    """        self.hit_head = (nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(), nn.Linear(512, 256),
                                       nn.GELU(), nn.Linear(256, 2)) if aux_hit else None)
        # голова Tres: та же форма, что у головы сигнал/шум, но один выход — время запаздывания
        # хита в НАНОСЕКУНДАХ. Создаётся ПОСЛЕДНЕЙ, чтобы веса всех прежних модулей совпали с
        # контролем lad_trc при том же зерне.
        self.tres_head = (nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(), nn.Linear(512, 256),
                                        nn.GELU(), nn.Linear(256, 1)) if tres else None)"""))

# ---- 3. forward ---------------------------------------------------------------------------
EDITS.append(("        outs, hit_outs = [], []",
              "        outs, hit_outs, tres_outs = [], [], []"))
EDITS.append((
    """            if self.hit_head is not None:
                hit_outs.append(self.hit_head(h[:num_real]))
        if self.hit_head is not None:
            return outs, hit_outs
        return outs""",
    """            if self.hit_head is not None:
                hit_outs.append(self.hit_head(h[:num_real]))
            if self.tres_head is not None:
                tres_outs.append(self.tres_head(h[:num_real]))
        if self.tres_head is not None:
            return outs, hit_outs, tres_outs
        if self.hit_head is not None:
            return outs, hit_outs
        return outs"""))

# ---- 4. фильтр: вместе с хитами режется и их t_res ----------------------------------------
EDITS.append((
    "        d.x, d.y, d.lab = d.x[k], d.y[k], d.lab[k]",
    """        # ВАЖНО: t_res — признак хита, и при отборе хитов он обязан резаться вместе с ними,
        # иначе длины разойдутся и потеря считалась бы по чужим хитам
        d.x, d.y, d.lab, d.tres = d.x[k], d.y[k], d.lab[k], d.tres[k]"""))

# ---- 5. сама кусочная потеря --------------------------------------------------------------
EDITS.append((
    "def angle_rad(pred, target):",
    '''def tres_piecewise(err, tau):
    """Кусочная ошибка Ивана Вячеславовича: линейная до tau, дальше логарифмическая, стык гладкий.

    u = |err| / tau;  f(u) = u при u <= 1 и 1 + log(u) при u > 1.
    Непрерывна в стыке (оба куска дают 1) и имеет непрерывную производную (слева 1, справа 1/u = 1).
    Деление на tau — это и есть «десятку перенормировать в единичку»: при tau = 10 нс ошибка в 10 нс
    даёт ровно 1. Смысл логарифма — его собственными словами: «там есть хиты, для которых большие
    времена срабатывания, и там сеть будет очень сильно ошибаться, потому что их в принципе
    посчитать правильно нельзя. Поэтому нужно сглаживать».
    """
    u = err.abs() / tau
    return torch.where(u <= 1.0, u, 1.0 + torch.log(u.clamp_min(1e-12)))


def angle_rad(pred, target):'''))

# ---- 6. метрики Tres в оценке --------------------------------------------------------------
EDITS.append((
    "def evaluate(model, loader, device, centered=False):\n"
    "    model.eval()\n"
    "    errs_per_pass, typ, w, losses, logs2 = None, [], [], [], []",
    "def evaluate(model, loader, device, centered=False, tres_tau=10.0):\n"
    "    model.eval()\n"
    "    errs_per_pass, typ, w, losses, logs2 = None, [], [], [], []\n"
    "    tres_err, tres_err_sig, tres_loss = [], [], []"))
EDITS.append((
    """            outs = res[0] if isinstance(res, tuple) else res
            angs = [angle_rad(o[:, :3], batch.n) for o in outs]""",
    """            outs = res[0] if isinstance(res, tuple) else res
            tr_outs = res[2] if isinstance(res, tuple) and len(res) > 2 else None
            if tr_outs is not None:
                err = (tr_outs[-1][:, 0].double() - batch.tres.to(outs[-1].device).double()).abs()
                tres_err.append(err.cpu().numpy())
                tres_err_sig.append(err[batch.y == 1].cpu().numpy())
                tres_loss.append(float(tres_piecewise(err, tres_tau).mean()))
            angs = [angle_rad(o[:, :3], batch.n) for o in outs]"""))
EDITS.append((
    """        "med_conf50": (float(np.median(e[np.argsort(np.concatenate(logs2))[:len(e) // 2]]))
                       if logs2 else float("nan")),
    }""",
    """        "med_conf50": (float(np.median(e[np.argsort(np.concatenate(logs2))[:len(e) // 2]]))
                       if logs2 else float("nan")),
        # Tres: медиана |предсказание − правда| в нс по ОСТАВЛЕННЫМ фильтром хитам и отдельно по
        # тем из них, что истинно сигнальные (чистота отбора 0.98, см. NOTES.md)
        "tres_med": float(np.median(np.concatenate(tres_err))) if tres_err else float("nan"),
        "tres_med_sig": (float(np.median(np.concatenate(tres_err_sig)))
                         if tres_err_sig and len(np.concatenate(tres_err_sig)) else float("nan")),
        "tres_loss": float(np.mean(tres_loss)) if tres_loss else float("nan"),
    }"""))

# ---- 7. ключи ------------------------------------------------------------------------------
EDITS.append((
    """    ap.add_argument("--aux-hit", type=float, default=0.0,
                    help="вес вспомогательной потери сигнал/шум по хитам (0 = выключена)")""",
    """    ap.add_argument("--aux-hit", type=float, default=0.0,
                    help="вес вспомогательной потери сигнал/шум по хитам (0 = выключена)")
    ap.add_argument("--tres-weight", type=float, default=0.0,
                    help="вес вспомогательной потери Tres по хитам (0 = выключена)")
    ap.add_argument("--tres-tau", type=float, default=10.0,
                    help="стык кусочной ошибки Tres в нс: до tau линейно, дальше логарифм")"""))

# ---- 8. создание модели ---------------------------------------------------------------------
EDITS.append((
    "                          aux_hit=a.aux_hit > 0, nll=a.nll, fc=fc, fc_period=fc_period).to(device)",
    "                          aux_hit=a.aux_hit > 0, nll=a.nll, fc=fc, fc_period=fc_period,\n"
    "                          tres=a.tres_weight > 0).to(device)"))

# ---- 9. бухгалтерия: шапка и столбцы журнала -------------------------------------------------
EDITS.append((
    '                f"feat=v2.3 data_dir={a.data_dir} seed={a.seed}\\n")',
    '                f"feat=v2.3 data_dir={a.data_dir} tres_w={a.tres_weight} tres_tau={a.tres_tau} "\n'
    '                f"seed={a.seed}\\n")'))
EDITS.append((
    '                "V_95° | V_Med_nuatm° | V_Med_nue2° | V_Med_взвеш° | V_Med_по_проходам° | V_Med_уверенные50%°\\n")',
    '                "V_95° | V_Med_nuatm° | V_Med_nue2° | V_Med_взвеш° | V_Med_по_проходам° | V_Med_уверенные50%° | "\n'
    '                "Tres_медиана_нс | Tres_медиана_сигнал_нс | Tres_потеря\\n")'))

# ---- 10. обучающий цикл: распаковка и слагаемое ----------------------------------------------
EDITS.append((
    "        outs, hit_outs = res if isinstance(res, tuple) else (res, None)",
    """        if isinstance(res, tuple) and len(res) > 2:
            outs, hit_outs, tres_outs = res
        elif isinstance(res, tuple):
            (outs, hit_outs), tres_outs = res, None
        else:
            outs, hit_outs, tres_outs = res, None, None"""))
EDITS.append((
    """        if hit_outs is not None:
            loss = loss + a.aux_hit * torch.stack([F.cross_entropy(o, batch.y) for o in hit_outs]).mean()""",
    """        if hit_outs is not None:
            loss = loss + a.aux_hit * torch.stack([F.cross_entropy(o, batch.y) for o in hit_outs]).mean()
        if tres_outs is not None:
            # Вспомогательная задача Ивана Вячеславовича: предсказать t_res каждого ОСТАВЛЕННОГО
            # фильтром хита. Усреднение по проходам петли — как у потери сигнал/шум. Вес 1 по
            # правилу Льва от 13.11: слагаемые складываются с единичными весами, если не сказано иное.
            tt = batch.tres.to(outs[-1].device).double()
            loss = loss + a.tres_weight * torch.stack(
                [tres_piecewise(o[:, 0].double() - tt, a.tres_tau).mean() for o in tres_outs]).mean()"""))

# ---- 11. вызов оценки и хвост строки журнала -------------------------------------------------
EDITS.append((
    "            v = evaluate(model, val_loader, device, a.centered)",
    "            v = evaluate(model, val_loader, device, a.centered, a.tres_tau)"))
EDITS.append((
    '''                    + " ".join(f"{m:.3f}" for m in v["per_pass"]) + f" | {v['med_conf50']:.3f}")''',
    '''                    + " ".join(f"{m:.3f}" for m in v["per_pass"]) + f" | {v['med_conf50']:.3f}"
                    + f" | {v['tres_med']:.3f} | {v['tres_med_sig']:.3f} | {v['tres_loss']:.4f}")'''))

# ---- 19. перенос весов: новая голова Tres в чекпойнте переноса отсутствует ------------------
# Найдено 16.11 первым же пуском: перенос идёт strict=True, и torch падает на шести ключах
# tres_head. Это правильное поведение базы («расхождение архитектур должно падать здесь»), а не
# её дефект, поэтому строгость сохраняется: переносится ВЕСЬ чекпойнт, а новой голове остаётся
# её собственная случайная инициализация, и список недостающих ключей утверждается — если
# когда-нибудь не хватит чего-то кроме tres_head, сборка-прогон упадёт, а не доучит молча.
EDITS.append((
    """        sd = torch.load(a.init_dir, map_location="cpu")
        model.load_state_dict(sd, strict=True)
        print(f"старт с весов {a.init_dir}", flush=True)""",
    """        sd = torch.load(a.init_dir, map_location="cpu")
        own = model.state_dict()
        missing = [k for k in own if k not in sd]
        assert all(k.startswith("tres_head.") for k in missing), \\
            f"в чекпойнте нет не только головы Tres: {[k for k in missing if not k.startswith('tres_head.')]}"
        assert not [k for k in sd if k not in own], f"лишние веса в чекпойнте: {[k for k in sd if k not in own]}"
        for k in missing:
            sd[k] = own[k]
        model.load_state_dict(sd, strict=True)
        print(f"старт с весов {a.init_dir}; голова Tres новая, ключей {len(missing)}", flush=True)"""))

out = src
for i, (old, new) in enumerate(EDITS, 1):
    n = out.count(old)
    if n != 1:
        sys.exit(f"ЗАМЕНА {i}: найдено {n} вхождений, нужно ровно одно:\n{old[:160]}")
    out = out.replace(old, new)
open(DST, "w").write(out)
print(f"замен сделано: {len(EDITS)}")
print("md5 результата:", hashlib.md5(out.encode()).hexdigest())
