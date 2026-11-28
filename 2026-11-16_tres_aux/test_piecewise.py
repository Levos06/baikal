#!/usr/bin/env python3
"""Проверка кусочной ошибки — функции, ВЫТАЩЕННОЙ ИЗ СОБРАННОГО СКРИПТА, а не её пересказа.

Пороги названы до счёта.
"""
import re, sys
import torch

src = open("train_dir_tres.py").read()
m = re.search(r"def tres_piecewise\(err, tau\):.*?\n    return torch\.where.*?\n", src, re.S)
if not m:
    sys.exit("не нашёл функцию в собранном скрипте")
ns = {"torch": torch}
exec(m.group(0), ns)
f = ns["tres_piecewise"]
tau = 10.0
ok = True

def check(name, got, limit, cmp="<="):
    global ok
    good = got <= limit if cmp == "<=" else got >= limit
    ok &= bool(good)
    print(f"  {name:52s} {got:12.3e}  порог {cmp} {limit:g}   {'OK' if good else 'ПРОВАЛ'}")

print("1. на линейном участке функция равна |err|/tau")
e = torch.linspace(-tau, tau, 2001)
check("макс |f(e) − |e|/tau| при |e| <= tau", float((f(e, tau) - e.abs() / tau).abs().max()), 1e-12)

print("2. непрерывность в стыке")
left, right = f(torch.tensor([tau - 1e-7]), tau), f(torch.tensor([tau + 1e-7]), tau)
check("|f(tau−0) − f(tau+0)|", float((left - right).abs()), 1e-7)
check("|f(tau) − 1| («десятка в единичку»)", float((f(torch.tensor([tau]), tau) - 1).abs()), 1e-12)

print("3. гладкость в стыке: производная слева и справа")
x = torch.tensor([tau - 1e-3, tau + 1e-3], requires_grad=True)
g = torch.autograd.grad(f(x, tau).sum(), x)[0] * tau      # d f / d err, умноженная на tau
check("|произв.слева − произв.справа| (в единицах 1/tau)", float((g[0] - g[1]).abs()), 1e-3)

print("4. за стыком — ровно логарифм")
e2 = torch.logspace(1.01, 3, 500) 
check("макс |f − (1 + log(e/tau))|", float((f(e2, tau) - (1 + torch.log(e2 / tau))).abs().max()), 1e-12)

print("5. чётность и монотонность")
e3 = torch.linspace(0.01, 500, 5000)
check("макс |f(e) − f(−e)|", float((f(e3, tau) - f(-e3, tau)).abs().max()), 1e-12)
check("минимальный прирост (монотонность)", float((f(e3, tau)[1:] - f(e3, tau)[:-1]).min()), 0.0, ">=")

print("6. сжатие хвоста — ради чего всё и делается")
for e_ns in (10.0, 50.0, 200.0, 1000.0):
    v = float(f(torch.tensor([e_ns]), tau))
    print(f"  ошибка {e_ns:7.1f} нс -> потеря {v:6.3f}  (линейная дала бы {e_ns/tau:7.1f})")
check("потеря при 1000 нс не больше 6", float(f(torch.tensor([1000.0]), tau)), 6.0)

print("7. КОНТРОЛЬ теста: функция, которая всегда 0, проверки 1 и 4 обязана провалить")
zero = lambda err, tau: torch.zeros_like(err)
bad1 = float((zero(e, tau) - e.abs() / tau).abs().max())
print(f"  нулевая функция на проверке 1 даёт {bad1:.3f} — она бы провалилась: "
      f"{'да' if bad1 > 1e-12 else 'НЕТ, тест пустой'}")
ok &= bad1 > 1e-12

print("\nИТОГ:", "все проверки пройдены" if ok else "ЕСТЬ ПРОВАЛЫ")
sys.exit(0 if ok else 1)
