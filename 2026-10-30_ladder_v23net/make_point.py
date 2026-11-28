#!/usr/bin/env python3
"""Сборка двух трейнеров ступеней точки трека из закрытого train_dir_tv23.py (копия train_dir_lad.py).

Зачем два, а не один с переключателем. Ступени 7 и 7а отвечают на разные вопросы и отличаются и
параметризацией, и потерей, поэтому каждая — свой файл, как велит правило проекта «новый эксперимент —
свой скрипт», а не флаг «старое/новое» внутри одного:

- `train_dir_lad_pt.py` (ступень 7) — то, чем точка считается у нас: голова предсказывает ПОПРАВКУ к
  центру масс видимых сетью хитов (якорь), потеря — ПОПЕРЕЧНЫЙ ПРОМАХ до истинной прямой
  |(p − r₀) × n| / |n|. Обе вещи взяты из материалов Гриши Плотникова, переданных Иваном Вячеславовичем
  25.10 (`track_anchor`, выходы `anchor_x/y/z`; «the point loss is the transverse distance to the true
  line; the along-line coordinate is not identifiable»), и перенесены сюда со скрипта 25.10 без изменений
  формул.
- `train_dir_lad_ptnaive.py` (ступень 7а) — поручение Ивана Вячеславовича буквально: точка предсказывается
  «с нуля» (проекция поперёк своего направления), потеря — НАИМЕНЬШЕЕ РАССТОЯНИЕ МЕЖДУ ПРЯМЫМИ. Формула
  взята дословно из закрытого `2026-10-28_r0_fixed/train_dir_r0_fix.py`, то есть уже с исправлением
  ошибки 28.10 (`|Δp·cr|`, а не сумма модулей покомпонентных произведений).

Разница ступеней 7 и 7а — ровно параметризация и метрика в потере; всё остальное (рецепт, данные, кат,
фильтр, зерно) одинаково, поэтому их сравнение и есть объяснение, почему потеря выбрана другая.

Каждая вставка проверяется на «кусок найден ровно один раз».
"""
import ast
import hashlib
import pathlib

SRC = pathlib.Path("train_dir_lad.py")
SRC_MD5 = "4d15bafbd08827057b95cb257aa7194a"
assert hashlib.md5(SRC.read_bytes()).hexdigest() == SRC_MD5, "исходник не тот"
BASE = SRC.read_text(encoding="utf-8")

HELPERS = '''R0_DIR = "/home/levos/experiments/2026-10-24_track_point"
POINT_SCALE = 30.0       # м: масштаб выхода головы и нормировка члена потери


def load_r0(split):
    """Метки точки трека, индексированные по eid события (NaN там, где метки нет). eid сквозные по
    исходному набору, поэтому таблица подходит и к шардам ката по сети без пересчёта."""
    d = np.load(f"{R0_DIR}/r0_{split}.npz")
    return torch.from_numpy(d["r0"].astype(np.float32))


def split_of(batch):
    """Батчи обучения идут из train, валидация — из val; различаем по флагу на батче."""
    return "val" if getattr(batch, "is_val", False) else "train"


'''

TRANSVERSE = '''def transverse_miss(p, r0, n):
    """Поперечный промах точки p до прямой (r0, n), метры. Вдоль прямой положение не определено,
    поэтому меряется только поперёк; скидки за перекос направления эта величина не даёт."""
    return torch.linalg.cross(p - r0, n, dim=1).norm(dim=1) / n.norm(dim=1).clamp_min(1e-9)


'''

LINE_DIST = '''def line_distance(p_pred, n_pred, p_true, n_true):
    """Наименьшее расстояние между двумя прямыми, метры (дословно из закрытого train_dir_r0_fix.py).
    Для почти параллельных прямых формула |Δp·(n×m)| / |n×m| вырождается, там берётся расстояние от
    точки до прямой. Именно модуль СКАЛЯРНОГО произведения: сумма модулей покомпонентных произведений
    была ошибкой, найденной 28.10."""
    dp = p_pred - p_true
    cr = torch.linalg.cross(n_pred, n_true, dim=1)
    nc = cr.norm(dim=1)
    skew = (dp * cr).sum(1).abs() / nc.clamp_min(1e-6)
    para = torch.linalg.cross(dp, n_true, dim=1).norm(dim=1) / n_true.norm(dim=1).clamp_min(1e-6)
    return torch.where(nc > 1e-3, skew, para)


'''

LOSS_ANCHOR = '''        if a.point_weight > 0:
            # якорь — центр масс хитов, которые видит сеть; голова учит только поправку к нему
            tgt = r0_table[split_of(batch)][batch.eid.cpu()].to(outs[-1].device)
            good = ~torch.isnan(tgt[:, 0])
            if good.any():
                p_pred = batch.anchor + outs[-1][:, -3:] * POINT_SCALE
                miss = transverse_miss(p_pred[good].double(), tgt[good].double(),
                                       batch.n[good].double())
                loss = loss + a.point_weight * (miss / POINT_SCALE).mean()
        opt.zero_grad(set_to_none=True)'''

LOSS_NAIVE = '''        if a.point_weight > 0:
            # точка «с нуля»: предсказание проецируется поперёк своего направления (вдоль прямой точка
            # не определена), потеря — наименьшее расстояние между прямыми, как в поручении
            tgt = r0_table[split_of(batch)][batch.eid.cpu()].to(outs[-1].device)
            good = ~torch.isnan(tgt[:, 0])
            if good.any():
                nd = F.normalize(outs[-1][:, :3], dim=1)
                raw = outs[-1][:, -3:] * POINT_SCALE
                p_pred = raw - (raw * nd).sum(1, keepdim=True) * nd
                d = line_distance(p_pred[good].double(), nd[good].double(),
                                  tgt[good].double(), batch.n[good].double())
                loss = loss + a.point_weight * (d / POINT_SCALE).mean()
        opt.zero_grad(set_to_none=True)'''

ANCHOR_RUN = '''def run_batch(model, batch, device, centered=False):
    batch = batch.to(device, non_blocking=True)
    # якорь считается ДО построения признаков: в featurize колонки x подменяются признаками
    batch.anchor = scatter(batch.x[:, 2:5] * NORM_STD[1:4].to(device), batch.batch, dim=0, reduce="mean")
    batch = featurize(batch)'''

TRANSFER_LOAD = '''        sd = torch.load(a.init_dir, map_location="cpu")
        # Голова точки — это три ЛИШНИХ выхода ТОЙ ЖЕ головы (4 → 7), поэтому строгая загрузка весов
        # переноса невозможна по построению: у head.4 другая форма, и torch падает с size mismatch.
        # Дефект найден 31.10 замером probe_point_weight.py — до того, как ступень заняла карту.
        # Переносим первые строки head.4 (направление и log σ²), три строки точки ставим в НУЛЬ:
        # тогда на первой эпохе выход головы точки равен нулю — у ступени 7 это ровно якорь, то есть
        # тривиальный ответ, который ступень обязана побить, у 7а — начало координат. В обоих случаях
        # старт определён и одинаков от запуска к запуску, а не случайное смещение на десятки метров.
        # Проверяется, что разошлись РОВНО эти два тензора и ровно по первой оси на 3.
        own = model.state_dict()
        assert set(own) == set(sd), "набор ключей весов не совпал — это не те веса"
        carried, grown = {}, []
        for k, v in sd.items():
            if own[k].shape == v.shape:
                carried[k] = v
                continue
            assert k in ("head.4.weight", "head.4.bias"), f"неожиданное расхождение формы: {k}"
            assert own[k].shape[1:] == v.shape[1:] and own[k].shape[0] == v.shape[0] + 3, \
                f"{k}: {tuple(own[k].shape)} против {tuple(v.shape)}"
            filled = torch.zeros_like(own[k])
            filled[:v.shape[0]] = v
            carried[k] = filled
            grown.append(k)
        model.load_state_dict(carried, strict=True)
        print(f"перенос: тензоров положено {len(carried)}, расширено нулями {grown}", flush=True)'''

def build(dst_name, helpers_extra, loss_block, anchor):
    t = BASE

    def sub(old, new, что):
        nonlocal t
        assert t.count(old) == 1, f"[{dst_name}: {что}] кусок найден {t.count(old)} раз, а не один"
        t = t.replace(old, new)

    # 1. метки точки, масштаб и метрика
    sub("def fixed_val_set(size, seed=0):", HELPERS + helpers_extra + "def fixed_val_set(size, seed=0):",
        "метки точки и метрика")
    # 2. голова: три числа сверх направления (и σ, если она есть)
    sub('                 aux_hit=False, nll=False, fc="last", fc_period=0):',
        '                 aux_hit=False, nll=False, fc="last", fc_period=0, predict_point=False):',
        "сигнатура модели")
    sub("        super().__init__(in_ch, 4 if nll else 3, layers=layers, loops=loops, grad_ckpt=grad_ckpt,",
        "        super().__init__(in_ch, (4 if nll else 3) + (3 if predict_point else 0),\n"
        "                         layers=layers, loops=loops, grad_ckpt=grad_ckpt,",
        "размер выхода головы")
    # 3. сбор σ при размере выхода >= 4 (с точкой он равен 7; дефект, найденный 29.10)
    sub("            if outs[-1].size(1) == 4:", "            if outs[-1].size(1) >= 4:",
        "сбор σ при большем выходе")
    # 4. ключ, сборка модели, таблица меток, шапка лога
    sub('    ap.add_argument("--tag", default=None)',
        '    ap.add_argument("--point-weight", type=float, default=0.0,\n'
        '                    help="вес члена потери с точкой трека (0 = головы точки нет вовсе)")\n'
        '    ap.add_argument("--tag", default=None)',
        "ключ --point-weight")
    sub("                          aux_hit=a.aux_hit > 0, nll=a.nll, fc=fc, fc_period=fc_period).to(device)",
        "                          aux_hit=a.aux_hit > 0, nll=a.nll, fc=fc, fc_period=fc_period,\n"
        "                          predict_point=a.point_weight > 0).to(device)",
        "сборка модели с головой точки")
    sub("    val_events = fixed_val_set(a.val_size)\n    fmodel = None",
        '    val_events = fixed_val_set(a.val_size)\n'
        '    r0_table = ({"train": load_r0("train"), "val": load_r0("val")}\n'
        '                if a.point_weight > 0 else None)\n'
        '    fmodel = None',
        "таблица меток точки")
    sub('                f"feat=v2.3 data_dir={a.data_dir} seed={a.seed}\\n")',
        '                f"feat=v2.3 data_dir={a.data_dir} point_weight={a.point_weight} "\n'
        '                f"point_mode=' + ("anchor_transverse" if anchor else "scratch_linedist") + ' "\n'
        '                f"seed={a.seed}\\n")',
        "поля точки в шапке лога")
    # 5. член потери
    sub("        opt.zero_grad(set_to_none=True)", loss_block, "член потери с точкой")
    # 6. якорь в run_batch — только у ступени 7
    if anchor:
        sub("def run_batch(model, batch, device, centered=False):\n"
            "    batch = featurize(batch.to(device, non_blocking=True))", ANCHOR_RUN, "якорь в run_batch")

    # 7. перенос весов в сеть с головой точки: head.4 стал шире на три строки
    sub('        sd = torch.load(a.init_dir, map_location="cpu")\n'
        '        model.load_state_dict(sd, strict=True)',
        TRANSFER_LOAD, "перенос с расширенной головой")

    ast.parse(t)
    pathlib.Path(dst_name).write_text(t, encoding="utf-8")
    print(f"{dst_name}: строк {len(t.splitlines())}, md5 {hashlib.md5(t.encode()).hexdigest()}")


build("train_dir_lad_pt.py", TRANSVERSE, LOSS_ANCHOR, anchor=True)
build("train_dir_lad_ptnaive.py", LINE_DIST, LOSS_NAIVE, anchor=False)
