"""Делает train_dir_detach.py: та же сеть, но градиент головы σ не доходит до кодировщика.

Поручение Ивана Вячеславовича 23.10: «направление — главное, неопределённость вторична. Стандартный подход:
градиенты с головы, которая предсказывает сигму, действуют только на соответствующей голове и блокируются
на кодировщик. У тебя это есть или нету? — Нету. — Вот. А сделай, пожалуйста».

Как сделано: голова у нас одна и выдаёт четыре числа, поэтому «блокировка» означает, что в члене потери
с σ скрытое состояние берётся отсечённым от графа (detach). Технически: голова вызывается второй раз на
detach-копии состояния, и log σ² берётся оттуда; направление — как было, с живым градиентом.
Запуск на кластере: python3 make_script.py
"""
HERE = "/home/levos/experiments/2026-10-24_sigma_detach"
SRC = "/home/levos/experiments/2026-10-21_soft_filter_direction/train_direction.py"

DOC = '''"""Копия 2026-10-21_soft_filter_direction/train_direction.py с блокировкой градиента головы σ
на кодировщик (2026-10-24_sigma_detach, поручение Ивана Вячеславовича 23.10).

Флаг --detach-sigma: log σ² считается головой от ОТСЕЧЁННОГО состояния, поэтому член потери с σ не тянет
общие веса — они оптимизируются только под угол. Без флага скрипт считает ровно то же, что исходник.
"""'''

FORWARD = '''            out = self.head(h[num_real:])          # мастер-вершины: по одной на событие, по порядку
            if self.detach_sigma:
                # направление — с живым градиентом, log σ² — от отсечённого состояния:
                # кодировщик оптимизируется только под угол (Иван Вячеславович, 23.10)
                out = torch.cat([out[:, :3], self.head(h[num_real:].detach())[:, 3:]], dim=1)
            outs.append(out)'''

s = open(SRC, encoding="utf-8").read()
s = DOC + s[s.index('"""', 3) + 3:]
s = s.replace("                 nll=False, fc=\"last\", fc_period=0, phys_edges=False):",
              "                 nll=False, fc=\"last\", fc_period=0, phys_edges=False, detach_sigma=False):", 1)
s = s.replace("        self.phys_edges = phys_edges",
              "        self.phys_edges = phys_edges\n        self.detach_sigma = detach_sigma", 1)
s = s.replace("            outs.append(self.head(h[num_real:]))   # мастер-вершины: по одной на событие, по порядку",
              FORWARD, 1)
s = s.replace('    ap.add_argument("--tag", default=None)',
              '    ap.add_argument("--detach-sigma", action="store_true",\n'
              '                    help="градиент члена с σ не доходит до кодировщика")\n'
              '    ap.add_argument("--tag", default=None)', 1)
s = s.replace("                          fc=fc, fc_period=fc_period, phys_edges=a.phys_edges).to(device)",
              "                          fc=fc, fc_period=fc_period, phys_edges=a.phys_edges,\n"
              "                          detach_sigma=a.detach_sigma).to(device)", 1)
s = s.replace('nll={a.nll} phys_edges={a.phys_edges} seed={a.seed}\\n")',
              'nll={a.nll} phys_edges={a.phys_edges} "\n'
              '                f"detach_sigma={a.detach_sigma} seed={a.seed}\\n")', 1)
open(f"{HERE}/train_dir_detach.py", "w", encoding="utf-8").write(s)
import ast
ast.parse(s)
for must in ("detach_sigma", "--detach-sigma", "h[num_real:].detach()"):
    assert must in s, must
print("train_dir_detach.py собран, строк:", s.count("\n") + 1)
