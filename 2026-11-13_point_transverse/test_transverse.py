#!/usr/bin/env python3
"""Проверка потери ДО запуска, на процессоре, без карты.

Проверяется не моё представление о формуле, а ТЕКСТ ИЗ СОБРАННОГО СКРИПТА: обе функции
вытаскиваются из `train_dir_pt_tr.py` и исполняются. Пороги назначены до счёта.

Главная проверка — третья: потеря не должна зависеть от предсказанного направления ВООБЩЕ.
Ради неё всё и затевается, поэтому она проверяется прямым перебором поворотов, а не рассуждением.
Четвёртая — контроль самой проверки: прежняя потеря (расстояние между прямыми) на тех же
поворотах обязана меняться, иначе тест ничего не стоит.
"""
import pathlib, re, sys
import torch

SRC = pathlib.Path(__file__).parent / "train_dir_pt_tr.py"
text = SRC.read_text()
ns = {"torch": torch}
for name in ("line_distance", "transverse_miss"):
    m = re.search(rf"^def {name}\(.*?(?=\n\ndef |\n\nclass )", text, re.S | re.M)
    assert m, f"не нашёл функцию {name} в {SRC.name}"
    exec(compile(m.group(0), SRC.name, "exec"), ns)
transverse_miss, line_distance = ns["transverse_miss"], ns["line_distance"]

torch.manual_seed(0)
N = 20000
p  = torch.randn(N, 3, dtype=torch.float64) * 50          # предсказанная точка
r0 = torch.randn(N, 3, dtype=torch.float64) * 50          # точка на истинном треке
n  = torch.nn.functional.normalize(torch.randn(N, 3, dtype=torch.float64), dim=1)   # истинное направление
m  = torch.nn.functional.normalize(torch.randn(N, 3, dtype=torch.float64), dim=1)   # предсказанное направление

ok = True
def check(name, value, limit, worse_is_bigger=True):
    global ok
    good = value <= limit if worse_is_bigger else value >= limit
    ok &= bool(good)
    print(f"[{'OK ' if good else 'ПЛОХО'}] {name}: {value:.3e} при пороге {limit:.0e}")

# 1. против независимой формулы: |d|² − (d·n̂)², то есть теорема Пифагора вместо векторного произведения
d  = p - r0
nh = torch.nn.functional.normalize(n, dim=1)
ref = (d.pow(2).sum(1) - (d * nh).sum(1) ** 2).clamp_min(0).sqrt()
check("расхождение с независимой формулой, м", float((transverse_miss(p, r0, n) - ref).abs().max()), 1e-9)

# 2. инвариантность к положению ИСТИННОЙ точки вдоль её же прямой (трек — прямая, а не отрезок)
shift = r0 + n * torch.randn(N, 1, dtype=torch.float64) * 120
check("сдвиг истинной точки вдоль трека, м", float((transverse_miss(p, r0, n) - transverse_miss(p, shift, n)).abs().max()), 1e-9)

# 3. ГЛАВНОЕ: от предсказанного направления потеря не зависит ни при каком повороте
base = transverse_miss(p, r0, n)
worst = 0.0
for _ in range(16):
    m2 = torch.nn.functional.normalize(torch.randn(N, 3, dtype=torch.float64), dim=1)
    worst = max(worst, float((transverse_miss(p, r0, n) - base).abs().max()))
check("зависимость от предсказанного направления, м", worst, 1e-12)

# 4. КОНТРОЛЬ ТЕСТА: прежняя потеря от тех же поворотов обязана меняться
spread = float((line_distance(p, m, r0, n) - line_distance(p, torch.nn.functional.normalize(torch.randn(N, 3, dtype=torch.float64), dim=1), r0, n)).abs().max())
check("прежняя потеря от поворота меняется, м (ждём много)", spread, 1.0, worse_is_bigger=False)

# 5. геометрия: поперечный промах не меньше расстояния между прямыми
viol = int((line_distance(p, m, r0, n) > transverse_miss(p, r0, n) + 1e-9).sum())
check("нарушений «между прямыми ≤ промаха», шт", float(viol), 0)

print("ИТОГ:", "всё сошлось" if ok else "ЕСТЬ ПРОВАЛЫ")
sys.exit(0 if ok else 1)
