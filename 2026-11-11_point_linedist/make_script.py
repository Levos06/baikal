#!/usr/bin/env python3
"""Сборка `train_dir_pt_ld.py` из двух уже проверенных скриптов — правками по месту, с
проверкой каждой замены.

Зачем так, а не руками. Нужен прогон, в котором сходятся три вещи, живущие сейчас в разных
файлах: голова точки с якорем (`2026-10-30_ladder_v23net/train_dir_lad_pt.py`), голова sigma
с верной блокировкой (`2026-11-07_sigma_block/train_dir_sigblock.py`) и потеря «расстояние
между прямыми» (исправленная формула из `2026-10-28_r0_fixed`). Закрытые скрипты не правятся;
основа — копия `train_dir_lad_pt.py`, она лежит рядом как `src_train_dir_lad_pt.py`.

Каждая замена утверждает, что её образец встретился РОВНО ожидаемое число раз: если источник
изменится, сборка упадёт, а не соберёт тихо не то.
"""
import hashlib
import pathlib

SRC = pathlib.Path(__file__).parent / "src_train_dir_lad_pt.py"
DST = pathlib.Path(__file__).parent / "train_dir_pt_ld.py"
SRC_MD5 = "81fbd07f3236205aa5ac3e7123e21f48"

s = SRC.read_text()
got = hashlib.md5(SRC.read_bytes()).hexdigest()
assert got == SRC_MD5, f"источник не тот: {got} вместо {SRC_MD5}"

EDITS = []


def sub(old, new, n=1):
    EDITS.append((old, new, n))


# ---------------------------------------------------------------- 1. модель: голова sigma
sub('                 aux_hit=False, nll=False, fc="last", fc_period=0, predict_point=False):',
    '                 aux_hit=False, nll=False, fc="last", fc_period=0, predict_point=False,\n'
    '                 sig_block=False):')

sub("""        self.hit_head = (nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(), nn.Linear(512, 256),
                                       nn.GELU(), nn.Linear(256, 2)) if aux_hit else None)
""",
    """        self.hit_head = (nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(), nn.Linear(512, 256),
                                       nn.GELU(), nn.Linear(256, 2)) if aux_hit else None)
        # голова sigma при --sig-block: та же форма, что у головы направления, но один выход.
        # Создаётся ПОСЛЕ всех остальных модулей — тогда веса пути направления тянутся из того же
        # потока случайных чисел и в том же порядке, что у модели без головы sigma
        # (обоснование и тест тождества — 2026-11-07_sigma_block).
        self.sig_head = (nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(),
                                       nn.Linear(512, 256), nn.GELU(),
                                       nn.Linear(256, 1)) if sig_block else None)
""")

sub("        outs, hit_outs = [], []\n", "        outs, hit_outs, sig_outs = [], [], []\n")

sub("""            if self.hit_head is not None:
                hit_outs.append(self.hit_head(h[:num_real]))
        if self.hit_head is not None:
            return outs, hit_outs
        return outs
""",
    """            if self.hit_head is not None:
                hit_outs.append(self.hit_head(h[:num_real]))
            if self.sig_head is not None:
                # ОТСЕЧЁННЫЙ вход: градиент sigma не уходит ни в кодировщик, ни в голову направления
                sig_outs.append(self.sig_head(h[num_real:].detach()))
        if self.sig_head is not None:
            return outs, hit_outs or None, sig_outs
        if self.hit_head is not None:
            return outs, hit_outs
        return outs
""")

# ------------------------------------------------- 2. потеря: расстояние между прямыми
sub('''def transverse_miss(p, r0, n):''',
    '''def line_distance(p_pred, n_pred, p_true, n_true):
    """Наименьшее расстояние МЕЖДУ ДВУМЯ ПРЯМЫМИ, метры — величина, которую 11.11 просили
    поставить в потерю. Формула исправленная: |Δp·[n×m]| / |n×m|, то есть модуль ОДНОГО
    скалярного произведения. В версии 27.10 стояла сумма модулей покомпонентных произведений —
    из-за неё расстояние между прямыми выходило БОЛЬШЕ поперечного промаха, чего быть не может
    (разбор в `2026-10-27_r0_cut`, исправление в `2026-10-28_r0_fixed`).

    Для почти параллельных прямых векторное произведение вырождается — там берётся расстояние
    от точки до прямой. Величина не зависит от того, где точка стоит вдоль СВОЕЙ прямой,
    поэтому проецировать предсказание не нужно."""
    dp = p_pred - p_true
    cr = torch.linalg.cross(n_pred, n_true, dim=1)
    nc = cr.norm(dim=1)
    skew = (dp * cr).sum(1).abs() / nc.clamp_min(1e-6)
    para = torch.linalg.cross(dp, n_true, dim=1).norm(dim=1) / n_true.norm(dim=1).clamp_min(1e-6)
    return torch.where(nc > 1e-3, skew, para)


def transverse_miss(p, r0, n):''')

sub("""        if a.point_weight > 0:
            # якорь — центр масс хитов, которые видит сеть; голова учит только поправку к нему
            tgt = r0_table[split_of(batch)][batch.eid.cpu()].to(outs[-1].device)
            good = ~torch.isnan(tgt[:, 0])
            if good.any():
                p_pred = batch.anchor + outs[-1][:, -3:] * POINT_SCALE
                miss = transverse_miss(p_pred[good].double(), tgt[good].double(),
                                       batch.n[good].double())
                loss = loss + a.point_weight * (miss / POINT_SCALE).mean()
""",
    """        if a.point_weight > 0:
            # Якорь — центр масс хитов, которые видит сеть; голова учит только поправку к нему
            # (параметризация та же, что у ступеней 7 и 10, чтобы число точки было с ними сравнимо).
            # Потеря — РАССТОЯНИЕ МЕЖДУ ПРЯМЫМИ: своей (точка плюс ПРЕДСКАЗАННОЕ направление) и
            # настоящей. Этим она, в отличие от поперечного промаха, связывает точку с углом —
            # ровно та связь, цену которой прогон и должен назвать.
            tgt = r0_table[split_of(batch)][batch.eid.cpu()].to(outs[-1].device)
            good = ~torch.isnan(tgt[:, 0])
            if good.any():
                p_pred = batch.anchor + outs[-1][:, -3:] * POINT_SCALE
                nd = F.normalize(outs[-1][:, :3], dim=1)
                d = line_distance(p_pred[good].double(), nd[good].double(),
                                  tgt[good].double(), batch.n[good].double())
                loss = loss + a.point_weight * (d / POINT_SCALE).mean()
""")

# --------------------------------------- 3. член sigma, запись потери и обрезка по группам
sub("        outs, hit_outs = res if isinstance(res, tuple) else (res, None)\n",
    """        if isinstance(res, tuple) and len(res) > 2:
            outs, hit_outs, sig_outs = res
        elif isinstance(res, tuple):
            (outs, hit_outs), sig_outs = res, None
        else:
            outs, hit_outs, sig_outs = res, None, None
""")

sub("""        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
""",
    """        # в журнал идёт потеря БЕЗ члена sigma: тогда столбец T_Loss сравним с прогонами без головы
        logged = loss
        if sig_outs is not None:
            # член sigma: theta ОТСЕЧЕНА, вход головы отсечён в forward — градиент этого слагаемого
            # доходит только до параметров sig_head и ни до одного параметра пути направления
            ls2 = [o[:, 0].double().clamp(-12, 4) for o in sig_outs]
            t2 = [ang.detach() ** 2 for ang in angs]
            loss = loss + a.sig_w * torch.stack(
                [(t * torch.exp(-l) + l).mean() for t, l in zip(t2, ls2)]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip > 0:
            # ОБРЕЗКА ПО ДВУМ ГРУППАМ: общая обрезка делит все градиенты на один множитель, и тогда
            # градиенты sigma влияли бы на длину шага направления — тождество ломалось бы здесь.
            if sig_outs is not None:
                torch.nn.utils.clip_grad_norm_(dir_params, a.clip)
                torch.nn.utils.clip_grad_norm_(model.sig_head.parameters(), a.clip)
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
""")

sub("        t_losses.append(loss.item())\n", "        t_losses.append(logged.item())\n")

# ------------------------------------------------- 4. оценка: sigma и метрики точки
sub("def evaluate(model, loader, device, centered=False):",
    "def evaluate(model, loader, device, centered=False, nll=False, r0_table=None):")

sub("""    errs_per_pass, typ, w, losses, logs2 = None, [], [], [], []
""",
    """    errs_per_pass, typ, w, losses, logs2 = None, [], [], [], []
    miss_all, dist_all = [], []
""")

sub("""            outs = res[0] if isinstance(res, tuple) else res
            angs = [angle_rad(o[:, :3], batch.n) for o in outs]
            losses.append(torch.stack([a.mean() for a in angs]).mean().item())
            if outs[-1].size(1) >= 4:
                logs2.append(outs[-1][:, 3].float().cpu().numpy())
""",
    """            outs = res[0] if isinstance(res, tuple) else res
            sig_outs = res[2] if isinstance(res, tuple) and len(res) > 2 else None
            angs = [angle_rad(o[:, :3], batch.n) for o in outs]
            losses.append(torch.stack([a.mean() for a in angs]).mean().item())
            # ВАЖНО: при голове точки столбец 3 — это уже не log s2, а первая компонента точки.
            # Поэтому log s2 берётся либо из отдельной головы, либо из столбца 3 ТОЛЬКО при --nll.
            if sig_outs is not None:
                logs2.append(sig_outs[-1][:, 0].float().cpu().numpy())
            elif nll and outs[-1].size(1) >= 4:
                logs2.append(outs[-1][:, 3].float().cpu().numpy())
            if r0_table is not None:
                # обе метрики точки считаются тут же, в обучении: 29.10 пришлось мерить точку
                # отдельным проходом, потому что в журнале её не было. Поперечный промах —
                # отчётное число (сравнимо с 0.924 м ступени 10), расстояние между прямыми —
                # то, что минимизируется. Второе НЕ МОЖЕТ быть больше первого: это встроенная
                # проверка на ту самую ошибку в формуле, что нашлась 28.10.
                tgt = r0_table[batch.eid.cpu()].to(outs[-1].device)
                good = ~torch.isnan(tgt[:, 0])
                if good.any():
                    p_pred = batch.anchor + outs[-1][:, -3:] * POINT_SCALE
                    nd = F.normalize(outs[-1][:, :3], dim=1)
                    miss_all.append(transverse_miss(p_pred[good].double(), tgt[good].double(),
                                                    batch.n[good].double()).cpu().numpy())
                    dist_all.append(line_distance(p_pred[good].double(), nd[good].double(),
                                                  tgt[good].double(),
                                                  batch.n[good].double()).cpu().numpy())
""")

sub("""        "med_conf50": (float(np.median(e[np.argsort(np.concatenate(logs2))[:len(e) // 2]]))
                       if logs2 else float("nan")),
    }
""",
    """        "med_conf50": (float(np.median(e[np.argsort(np.concatenate(logs2))[:len(e) // 2]]))
                       if logs2 else float("nan")),
        "miss50": (float(np.median(np.concatenate(miss_all))) if miss_all else float("nan")),
        "miss90": (float(np.percentile(np.concatenate(miss_all), 90)) if miss_all else float("nan")),
        "dist50": (float(np.median(np.concatenate(dist_all))) if dist_all else float("nan")),
    }
""")

sub("            v = evaluate(model, val_loader, device, a.centered)\n",
    "            v = evaluate(model, val_loader, device, a.centered, nll=a.nll,\n"
    "                         r0_table=(r0_table['val'] if r0_table is not None else None))\n")

sub("""                    + " ".join(f"{m:.3f}" for m in v["per_pass"]) + f" | {v['med_conf50']:.3f}")
""",
    """                    + " ".join(f"{m:.3f}" for m in v["per_pass"]) + f" | {v['med_conf50']:.3f}"
                    + f" | {v['miss50']:.3f} | {v['miss90']:.3f} | {v['dist50']:.3f}")
""")

sub('''                "V_95° | V_Med_nuatm° | V_Med_nue2° | V_Med_взвеш° | V_Med_по_проходам° | V_Med_уверенные50%°\\n")''',
    '''                "V_95° | V_Med_nuatm° | V_Med_nue2° | V_Med_взвеш° | V_Med_по_проходам° | V_Med_уверенные50%°"
                " | Промах50_м | Промах90_м | Между_прямыми50_м\\n")''')

# ------------------------------------------------- 5. шапка и флаги
sub('                f"point_mode=anchor_transverse "\n',
    '                f"point_mode=anchor_linedist sig_block={a.sig_block} sig_w={a.sig_w} "\n')

sub('''    ap.add_argument("--point-weight", type=float, default=0.0,''',
    '''    ap.add_argument("--sig-block", action="store_true",
                    help="отдельная голова sigma от h.detach(); потеря направления остаётся mean(theta), "
                         "без квадрата и без множителя exp(-log s2) — тождество с прогоном без головы")
    ap.add_argument("--sig-w", type=float, default=1.0, help="вес члена sigma")
    ap.add_argument("--point-weight", type=float, default=0.0,''')

sub("                          predict_point=a.point_weight > 0).to(device)\n",
    """                          predict_point=a.point_weight > 0,
                          sig_block=a.sig_block).to(device)
    assert not (a.nll and a.sig_block), "--nll и --sig-block вместе бессмысленны: это две разные потери"
    # параметры пути направления = всё, кроме головы sigma
    dir_params = [q for n_, q in model.named_parameters() if not n_.startswith("sig_head.")]
""")

# ------------------------------------------------- 6. перенос: препарирование плюс рост головы
sub("""        own = model.state_dict()
        assert set(own) == set(sd), "набор ключей весов не совпал — это не те веса"
        carried, grown = {}, []
        for k, v in sd.items():
            if own[k].shape == v.shape:
                carried[k] = v
                continue
            assert k in ("head.4.weight", "head.4.bias"), f"неожиданное расхождение формы: {k}"
            assert own[k].shape[1:] == v.shape[1:] and own[k].shape[0] == v.shape[0] + 3,                 f"{k}: {tuple(own[k].shape)} против {tuple(v.shape)}"
            filled = torch.zeros_like(own[k])
            filled[:v.shape[0]] = v
            carried[k] = filled
            grown.append(k)
        model.load_state_dict(carried, strict=True)
        print(f"перенос: тензоров положено {len(carried)}, расширено нулями {grown}", flush=True)
""",
    """        own = model.state_dict()
        carried, grown, split = {}, [], []
        # Источник переноса — чекпойнт лестницы: голова на 4 выхода (направление 3 + log s2).
        # Здесь голова другая: направление 3 + точка 3, а log s2 вынесен в отдельную голову.
        # Поэтому последний слой головы делится: строки 0-2 -> направление, строка 3 -> sig_head,
        # строки точки ставятся в НУЛЬ (на первой эпохе выход головы точки равен нулю, то есть
        # ответ ровно «якорь» — тривиальный ответ, который прогон обязан побить, и старт
        # одинаков от запуска к запуску). Слои головы до последнего копируются и в sig_head.
        keys4 = [k for k in sd if k.startswith("head.") and sd[k].shape and sd[k].shape[0] == 4]
        if a.sig_block:
            assert len(keys4) == 2, f"ожидались вес и смещение головы на 4 выхода, нашлось {keys4}"
            last = sorted({k.rsplit('.', 1)[0] for k in keys4})
            assert len(last) == 1, last
            last = last[0]
        for k, v in sd.items():
            if a.sig_block and k in keys4:
                filled = torch.zeros_like(own[k])          # строки точки остаются нулевыми
                assert own[k].shape[0] == 6, f"{k}: ожидалось 6 выходов, а не {own[k].shape[0]}"
                filled[:3] = v[:3]
                carried[k] = filled
                carried[k.replace(last, "sig_" + last)] = v[3:].clone()
                split.append(k)
                continue
            if a.sig_block and k.startswith("head."):
                carried["sig_" + k] = v.clone()
                carried[k] = v.clone()
                continue
            if own[k].shape == v.shape:
                carried[k] = v
                continue
            assert k in ("head.4.weight", "head.4.bias"), f"неожиданное расхождение формы: {k}"
            assert own[k].shape[1:] == v.shape[1:] and own[k].shape[0] == v.shape[0] + 3, \\
                f"{k}: {tuple(own[k].shape)} против {tuple(v.shape)}"
            filled = torch.zeros_like(own[k])
            filled[:v.shape[0]] = v
            carried[k] = filled
            grown.append(k)
        missing = [k for k in own if k not in carried]
        assert not missing, f"остались незаполненные веса: {missing}"
        model.load_state_dict(carried, strict=True)
        print(f"перенос: тензоров положено {len(carried)}, расширено нулями {grown}, "
              f"препарировано на направление+sigma {split}", flush=True)
""")

for old, new, n in EDITS:
    cnt = s.count(old)
    assert cnt == n, f"образец встретился {cnt} раз, ожидалось {n}:\n{old[:200]}"
    s = s.replace(old, new, n)

DST.write_text(s)
print(f"собран {DST.name}: правок {len(EDITS)}, строк {len(s.splitlines())}, "
      f"md5 {hashlib.md5(s.encode()).hexdigest()}")
