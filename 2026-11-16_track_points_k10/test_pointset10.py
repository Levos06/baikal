#!/usr/bin/env python3
"""Проверка десятиточечной потери ДО запуска, на процессоре, без карты.

Проверяется не моё представление о формуле, а ТЕКСТ ИЗ СОБРАННОГО СКРИПТА: функции вытаскиваются
из `train_dir_tp_k10.py` и исполняются. Пороги назначены ДО счёта и записаны здесь.

Главная проверка этого теста — 6: новая формула с K = 3 обязана дать В ТОЧНОСТИ прежние три точки
трёхточки (функция берётся из скрипта 14.11, а не переписывается). Если она это делает, то
десятиточка — действительно то же правило с другой густотой, и сравнение с tp_tr_s0 парное.
Проверка 7 меряет скидку за перекос. ПЕРВАЯ ПОПЫТКА БЫЛА НЕВЕРНОЙ, записываю как было: я взял
порог 0.134 % из теста 14.11 и получил 23 % — но 0.134 мерилось в оговорённой конфигурации
(`make_events` с заданным основанием перпендикуляра), а у меня предсказанная точка была случайной.
Сравнивались разные постановки. Исправлено так: конфигурация берётся ИЗ ТОГО ЖЕ теста 14.11, и
скидка меряется на ней для K = 3 и K = 10 рядом. Порог назван до счёта и он парный: у десяти точек
скидка не больше, чем у трёх, потому что обмануть надо больше точек сразу.
"""
import pathlib, re
import torch, torch.nn.functional as F

HERE = pathlib.Path(__file__).parent
SRC = HERE / "train_dir_tp_k10.py"
OLD = HERE.parent / "2026-11-14_track_points" / "train_dir_tp_k3.py"
text, old_text = SRC.read_text(), OLD.read_text()

def scatter(src, index, dim=0, dim_size=None, reduce="sum"):
    out = torch.full((dim_size,), float("inf") if reduce == "min" else float("-inf"), dtype=src.dtype)
    for i in range(dim_size):
        v = src[index == i]
        out[i] = v.min() if reduce == "min" else v.max()
    return out

def grab(txt, name, ns):
    m = re.search(rf"^def {name}\(.*?(?=\n\ndef |\n\nclass |\n\n\n|\n\n#)", txt, re.S | re.M)
    assert m, f"не нашёл функцию {name}"
    exec(compile(m.group(0), "src", "exec"), ns)
    return ns[name]

# K берётся ИЗ СКРИПТА, а не задаётся здесь
mk = re.search(r"^K_POINTS = (\d+)$", text, re.M)
assert mk, "в скрипте нет K_POINTS"
K = int(mk.group(1))
ns = {"torch": torch, "F": F, "scatter": scatter, "K_POINTS": K}
transverse_miss = grab(text, "transverse_miss", ns)
line_distance = grab(text, "line_distance", ns)
points10 = grab(text, "track_points_k10", ns)
pointset_miss = grab(text, "pointset_miss", ns)
ns3 = {"torch": torch, "F": F, "scatter": scatter}
grab(old_text, "transverse_miss", ns3)
points3_old = grab(old_text, "track_points_k3", ns3)

torch.manual_seed(7)
E, H = 64, 40
r0 = torch.randn(E, 3, dtype=torch.float64) * 50
n = F.normalize(torch.randn(E, 3, dtype=torch.float64), dim=1)
bi = torch.arange(E).repeat_interleave(H)
s_true = (torch.rand(E * H, dtype=torch.float64) * 2 - 1) * 120
xyz = r0[bi] + s_true.unsqueeze(1) * n[bi] + torch.randn(E * H, 3, dtype=torch.float64) * 3
pts = points10(xyz, bi, r0, n, E)

fails = []
def check(name, got, thr, mode="<="):
    ok = got <= thr if mode == "<=" else got >= thr
    print(f"  {name:55s} {got:.3e}  порог {mode} {thr}   {'OK' if ok else 'ПРОВАЛ'}")
    if not ok: fails.append(name)

print(f"K из скрипта = {K}")
assert K == 10, f"ожидались десять точек, в скрипте {K}"
print("1. все K точек лежат НА истинном треке")
d = torch.stack([transverse_miss(pts[:, j], r0, n) for j in range(K)], 1)
check("макс расстояние точки до истинной прямой, м", float(d.abs().max()), 1e-9)

print("2. крайние точки — ровно концы участка хитов")
nh = n
s = ((xyz - r0[bi]) * nh[bi]).sum(1)
smin = torch.stack([s[bi == i].min() for i in range(E)])
smax = torch.stack([s[bi == i].max() for i in range(E)])
e0 = r0 + smin.unsqueeze(1) * nh
e1 = r0 + smax.unsqueeze(1) * nh
check("макс |первая точка − начало участка|, м", float((pts[:, 0] - e0).norm(dim=1).max()), 1e-9)
check("макс |последняя точка − конец участка|, м", float((pts[:, -1] - e1).norm(dim=1).max()), 1e-9)

print("3. точки равноотстоящие")
step = (pts[:, 1:] - pts[:, :-1]).norm(dim=2)
check("макс разброс шага внутри события, м", float((step.max(1).values - step.min(1).values).max()), 1e-9)

print("4. сдвиг истинной точки вдоль её же прямой ничего не меняет")
pts2 = points10(xyz, bi, r0 + 37.0 * nh, n, E)
check("макс |сдвиг точек|, м", float((pts - pts2).norm(dim=2).max()), 1e-9)

print("5. при верном направлении потеря равна поперечному промаху")
p_pred = r0 + torch.randn(E, 1, dtype=torch.float64) * 25 * nh + \
         torch.randn(E, 3, dtype=torch.float64) * 4
ps = pointset_miss(pts, p_pred, n)
mi = transverse_miss(p_pred, r0, n)
check("макс |потеря − поперечный промах|, м", float((ps - mi).abs().max()), 1e-9)

print("6. ГЛАВНАЯ: та же формула при K = 3 даёт в точности прежние три точки")
ns_k3 = dict(ns); ns_k3["K_POINTS"] = 3
points3_new = grab(text, "track_points_k10", ns_k3)
check("макс |новая(K=3) − старая трёхточка|, м",
      float((points3_new(xyz, bi, r0, n, E) - points3_old(xyz, bi, r0, n, E)).norm(dim=2).max()), 1e-9)

print("7. скидка за перекос, парно с трёхточкой на конфигурации теста 14.11")
OLDT = (HERE.parent / "2026-11-14_track_points" / "test_pointset.py").read_text()
nsh = {"torch": torch, "F": F, "D": torch.float64}
make_events = grab(OLDT, "make_events", nsh)
rotate = grab(OLDT, "rotate", nsh)

def discount(fn, kpts, foot_frac, phi_max, n_ev=2000, n_rot=64):
    torch.manual_seed(11)
    xyz_, idx_, r0_, n_, pp_, _, _, _ = make_events(n_ev, foot_frac=foot_frac)
    nh_ = F.normalize(n_, dim=1)
    P = fn(xyz_, idx_, r0_, n_, n_ev)
    assert P.size(1) == kpts, f"ожидалось {kpts} точек, получено {P.size(1)}"
    base = pointset_miss(P, pp_, nh_)
    best = base.clone()
    for _ in range(n_rot):
        ax_ = torch.randn(n_ev, 3, dtype=torch.float64)
        ph_ = (torch.rand(n_ev, 1, dtype=torch.float64) * 2 - 1) * phi_max
        best = torch.minimum(best, pointset_miss(P, pp_, F.normalize(rotate(nh_, ax_, ph_), dim=1)))
    share = float((best < base - 1e-9).double().mean())
    return share, float(((base - best) / base.clamp_min(1e-12)).max())

for ff, label in ((0.0, "основание перпендикуляра в середине участка"),
                  (0.5, "основание снесено на половину длины участка")):
    s3, r3 = discount(points3_old, 3, ff, 0.052)
    s10, r10 = discount(points10, 10, ff, 0.052)
    print(f"  {label}:")
    print(f"      трёхточка:   доля {s3:.3f}, максимальная скидка {r3*100:8.4f} %")
    print(f"      десятиточка: доля {s10:.3f}, максимальная скидка {r10*100:8.4f} %")
    check(f"скидка K=10 не больше, чем у K=3 ({ff})", r10, r3 + 1e-9)

print("8. КОНТРОЛЬ теста: расстояние между прямыми на той же конфигурации скидку ДАЁТ")
torch.manual_seed(11)
xyz_, idx_, r0_, n_, pp_, _, _, _ = make_events(2000, foot_frac=0.0)
nh_ = F.normalize(n_, dim=1)
b = line_distance(pp_, nh_, r0_, n_)
best = b.clone()
for _ in range(64):
    ax_ = torch.randn(2000, 3, dtype=torch.float64)
    ph_ = (torch.rand(2000, 1, dtype=torch.float64) * 2 - 1) * 0.052
    best = torch.minimum(best, line_distance(pp_, F.normalize(rotate(nh_, ax_, ph_), dim=1), r0_, n_))
dl = float(((b - best) / b.clamp_min(1e-12)).max()) * 100
print(f"  скидка у расстояния между прямыми при тех же 3°: {dl:.1f} %")
check("контроль: у старой потери скидка велика, %", dl, 1.0, ">=")

print("\nИТОГ:", "все проверки пройдены" if not fails else f"ПРОВАЛЕНО: {fails}")
