"""Тест: блокировка головы sigma не меняет НИ ОДНОГО градиента пути направления.

Доказывается не статистикой, а побитово. Три проверки на одном и том же настоящем батче:

  1. КОНТРОЛЬ ШУМА. Модель без головы sigma прогоняется ДВАЖДЫ. Разница градиентов между двумя
     прогонами одной и той же модели — это порог, ниже которого ничего утверждать нельзя
     (недетерминированные ядра cuDNN/scatter). Контроль считается ПЕРВЫМ, до вывода.
  2. ТОЖДЕСТВО. Модель с --sig-block, те же веса пути направления, тот же батч. Для каждого
     параметра пути направления разница градиентов сравнивается с порогом из п.1.
     Отдельно: градиенты самой головы sigma обязаны быть НЕнулевыми — иначе sigma не учится.
  3. ПРЕПАРИРОВАНИЕ. Чекпойнт прогона лестницы (голова на 4 выхода) кладётся в блокированную
     модель через dissect_state, и проверяется, что она считает то же направление и ту же
     log sigma^2, что исходная модель с nll=True.

Запуск (на кластере, где лежат данные):
  python3 test_grads.py --device cuda:0 [--ckpt <путь к best_lad_*.pt>]
"""
import argparse
import sys

import torch
import torch.nn.functional as F

import train_dir_sigblock as T


def one_batch(device, filter_tag, thr, batch_size, seed):
    torch.manual_seed(seed)
    # загрузчик именно из torch_geometric: обычный default_collate не умеет склеивать Data
    loader = T.DataLoader(T.DirDataset("train"), batch_size=batch_size, num_workers=0)
    fmodel = T.load_signal_noise(filter_tag, device)
    for raw in loader:
        b, _ = T.filter_batch(fmodel, raw, device, thr)
        if b is not None:
            return b
    raise SystemExit("ни одного батча не пережило фильтр")


def build(device, sig_block, nll, seed, args):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    m = T.DirLoopedMPNN(args.layers, args.loops, grad_ckpt=args.grad_ckpt, keep_input=False,
                        in_ch=T.IN_DIM + 4, aux_hit=True, nll=nll, fc="last", fc_period=0,
                        sig_block=sig_block).to(device)
    return m


def grads_of(model, batch, device, norm_pen, aux_hit, sig_w, clip):
    """Один шаг назад. Возвращает словарь имя -> градиент (после обрезки, как в обучении)."""
    model.train()
    b, res = T.run_batch(model, batch.clone(), device, centered=True)
    if isinstance(res, tuple) and len(res) > 2:
        outs, hit_outs, sig_outs = res
    elif isinstance(res, tuple):
        (outs, hit_outs), sig_outs = res, None
    else:
        outs, hit_outs, sig_outs = res, None, None
    angs = [T.angle_rad(o[:, :3], b.n) for o in outs]
    loss = torch.stack([a.mean() for a in angs]).mean()
    loss = loss + norm_pen * torch.stack(
        [((o[:, :3].norm(dim=1) - 1) ** 2).mean() for o in outs]).mean()
    if hit_outs is not None:
        loss = loss + aux_hit * torch.stack([F.cross_entropy(o, b.y) for o in hit_outs]).mean()
    if sig_outs is not None:
        ls2 = [o[:, 0].double().clamp(-12, 4) for o in sig_outs]
        t2 = [a.detach() ** 2 for a in angs]
        loss = loss + sig_w * torch.stack(
            [(t * torch.exp(-l) + l).mean() for t, l in zip(t2, ls2)]).mean()
    model.zero_grad(set_to_none=True)
    loss.backward()
    if clip > 0:
        dir_p = [q for n_, q in model.named_parameters() if not n_.startswith("sig_head.")]
        if sig_outs is not None:
            torch.nn.utils.clip_grad_norm_(dir_p, clip)
            torch.nn.utils.clip_grad_norm_(model.sig_head.parameters(), clip)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    return {n_: (q.grad.detach().clone() if q.grad is not None else None)
            for n_, q in model.named_parameters()}


def sigma_term_grad(model, batch, device, sig_w):
    """ТОЧНАЯ проверка блокировки: берём ТОЛЬКО член sigma и дифференцируем его по параметрам пути
    направления. Если ребро срезано, ответ — ноль или None у каждого параметра, и никакого порога
    для этого не нужно: это не измерение, а тождество.

    Возвращает (сколько параметров получили ненулевой градиент, максимум |grad|, сколько None)."""
    model.train()
    b, res = T.run_batch(model, batch.clone(), device, centered=True)
    outs, _hit, sig_outs = res
    angs = [T.angle_rad(o[:, :3], b.n) for o in outs]
    ls2 = [o[:, 0].double().clamp(-12, 4) for o in sig_outs]
    t2 = [a.detach() ** 2 for a in angs]
    sig_term = sig_w * torch.stack([(t * torch.exp(-l) + l).mean() for t, l in zip(t2, ls2)]).mean()
    dir_p = [q for n_, q in model.named_parameters() if not n_.startswith("sig_head.")]
    gs = torch.autograd.grad(sig_term, dir_p, allow_unused=True, retain_graph=False)
    nonzero = sum(1 for g in gs if g is not None and float(g.abs().max()) > 0)
    mx = max([float(g.abs().max()) for g in gs if g is not None], default=0.0)
    return nonzero, mx, sum(1 for g in gs if g is None), len(dir_p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--norm-pen", type=float, default=0.1)
    ap.add_argument("--aux-hit", type=float, default=1.0)
    ap.add_argument("--sig-w", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="как в обучении лестницы (там grad_ckpt=True)")
    ap.add_argument("--filter", default="fclast_L2_N3_v23_s1")
    ap.add_argument("--filter-thr", type=float, default=0.5)
    ap.add_argument("--data-dir", default="/home/levos/experiments/data_direction_cutnet")
    ap.add_argument("--repeats", type=int, default=5,
                    help="сколько раз прогнать модель без головы для оценки шума недетерминированных ядер")
    ap.add_argument("--ckpt", default=None, help="чекпойнт прогона лестницы для проверки препарирования")
    a = ap.parse_args()
    T.DATA_DIR = a.data_dir
    device = torch.device(a.device)
    print(f"устройство {device}, grad_ckpt={a.grad_ckpt}, clip={a.clip}, данные {a.data_dir}", flush=True)

    batch = one_batch(device, a.filter, a.filter_thr, a.batch, a.seed)
    print(f"батч: событий {batch.num_graphs}, хитов {batch.x.size(0)}", flush=True)

    # --- п.1 КОНТРОЛЬ ШУМА: одна и та же модель дважды -------------------------------------------
    plain = build(device, sig_block=False, nll=False, seed=a.seed, args=a)
    reps = [grads_of(plain, batch, device, a.norm_pen, a.aux_hit, a.sig_w, a.clip)
            for _ in range(a.repeats)]
    g1 = reps[0]
    noise = max(float((reps[i][k] - reps[j][k]).abs().max())
                for k in g1 if g1[k] is not None
                for i in range(len(reps)) for j in range(i + 1, len(reps)))
    scale = max(float(g1[k].abs().max()) for k in g1 if g1[k] is not None)
    print(f"\n[1] КОНТРОЛЬ: модель без головы sigma {a.repeats} раз на одном батче —")
    print(f"    максимум |Δgrad| между повторами одной и той же модели = {noise:.3e}")
    print(f"    (для масштаба: максимум самого |grad| = {scale:.3e}, то есть шум "
          f"{noise / scale:.1e} от величины)", flush=True)

    # --- п.2 ТОЖДЕСТВО ---------------------------------------------------------------------------
    blocked = build(device, sig_block=True, nll=False, seed=a.seed, args=a)
    sd = blocked.state_dict()
    for k, v in plain.state_dict().items():
        assert k in sd and sd[k].shape == v.shape, f"несовпадение путей направления: {k}"
        sd[k] = v.clone()
    blocked.load_state_dict(sd, strict=True)
    shared = [k for k in plain.state_dict()]
    print(f"    веса пути направления скопированы: {len(shared)} тензоров; "
          f"у блокированной модели лишних только {len(sd) - len(shared)} (голова sigma)", flush=True)

    gb = grads_of(blocked, batch, device, a.norm_pen, a.aux_hit, a.sig_w, a.clip)
    worst_k, worst = None, 0.0
    missing = []
    for k in g1:
        if g1[k] is None:
            continue
        if gb.get(k) is None:
            missing.append(k)
            continue
        d = float((g1[k] - gb[k]).abs().max())
        if d > worst:
            worst_k, worst = k, d
    sig_keys = [k for k in gb if k.startswith("sig_head.")]
    sig_norm = max(float(gb[k].abs().max()) for k in sig_keys)
    nz, mx, nones, ndir = sigma_term_grad(blocked, batch, device, a.sig_w)
    print(f"\n[2a] ТОЧНАЯ ПРОВЕРКА: градиент ОДНОГО ЧЛЕНА SIGMA по параметрам направления")
    print(f"     параметров направления {ndir}: из них None (член их вообще не касается) {nones}, "
          f"с ненулевым градиентом {nz}, максимум |grad| = {mx:.3e}")
    ok2a = (nz == 0 and mx == 0.0)
    print(f"     ВЕРДИКТ: {'ПРОЙДЕН — ребро срезано тождественно, без порогов' if ok2a else 'ПРОВАЛЕН'}")
    print(f"\n[2b] ПОЛНЫЙ ШАГ: параметров пути направления сверено "
          f"{sum(1 for k in g1 if g1[k] is not None)}")
    print(f"     максимум |Δgrad| «без головы» против «с блокировкой» = {worst:.3e}  (на {worst_k})")
    print(f"     порог: шум повторов одной модели                     = {noise:.3e}")
    if missing:
        print(f"     ВНИМАНИЕ: у блокированной модели нет градиента для {missing}")
    print(f"     голова sigma учится: max|grad| по её {len(sig_keys)} тензорам = {sig_norm:.3e}")
    ok2 = ok2a and (worst <= noise) and not missing and sig_norm > 0
    print(f"     ВЕРДИКТ: {'ПРОЙДЕН' if ok2 else 'ПРОВАЛЕН'}", flush=True)

    # --- п.3 ПРЕПАРИРОВАНИЕ --------------------------------------------------------------------
    ok3 = None
    if a.ckpt:
        sd4 = torch.load(a.ckpt, map_location="cpu")
        old = build(device, sig_block=False, nll=True, seed=a.seed, args=a)
        old.load_state_dict(sd4, strict=True)
        new = build(device, sig_block=True, nll=False, seed=a.seed, args=a)
        new.load_state_dict(T.dissect_state(sd4, new), strict=True)
        old.eval(); new.eval()
        with torch.no_grad():
            _, r_old = T.run_batch(old, batch.clone(), device, centered=True)
            _, r_new = T.run_batch(new, batch.clone(), device, centered=True)
        o_out = r_old[0] if isinstance(r_old, tuple) else r_old
        n_out, _, n_sig = r_new
        d_dir = max(float((a_[:, :3] - b_[:, :3]).abs().max()) for a_, b_ in zip(o_out, n_out))
        d_sig = max(float((a_[:, 3:4] - b_).abs().max()) for a_, b_ in zip(o_out, n_sig))
        s_dir = max(float(a_[:, :3].abs().max()) for a_ in o_out)
        s_sig = max(float(a_[:, 3:4].abs().max()) for a_ in o_out)
        # Побитового равенства здесь быть НЕ МОЖЕТ: исходная голова считает 4 канала одним
        # умножением (4x256), препарированная — 3x256 и отдельно 1x256. Форма GEMM другая, порядок
        # накопления другой, и расхождение порядка округления float32 (~1e-7 от величины)
        # неизбежно. Поэтому допуск относительный: 1e-5 от масштаба самого выхода.
        TOL = 1e-5
        print(f"\n[3] ПРЕПАРИРОВАНИЕ {a.ckpt}")
        print(f"    направление: максимум |Δ| = {d_dir:.3e} при масштабе {s_dir:.3e} "
              f"→ относительно {d_dir / s_dir:.1e}")
        print(f"    log sigma^2: максимум |Δ| = {d_sig:.3e} при масштабе {s_sig:.3e} "
              f"→ относительно {d_sig / s_sig:.1e}")
        print(f"    допуск {TOL:.0e} относительных (округление float32 при смене формы умножения)")
        ok3 = (d_dir / s_dir < TOL) and (d_sig / s_sig < TOL)
        print(f"    ВЕРДИКТ: {'ПРОЙДЕН — те же числа в пределах округления, меняется только путь градиента' if ok3 else 'ПРОВАЛЕН'}",
              flush=True)
    else:
        print("\n[3] ПРЕПАРИРОВАНИЕ пропущено (не задан --ckpt)")

    print(f"\nИТОГ: контроль {noise:.3e} | тождество {'ок' if ok2 else 'НЕТ'}"
          f" | препарирование {'ок' if ok3 else ('НЕТ' if ok3 is False else 'не проверялось')}")
    sys.exit(0 if (ok2 and ok3 is not False) else 1)


if __name__ == "__main__":
    main()
