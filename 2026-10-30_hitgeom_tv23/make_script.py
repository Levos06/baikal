#!/usr/bin/env python3
"""Сборка train_dir_hgtv23.py: плотная подсказка на геометрию хита в режиме переноса на наборе v2.3.

Основа — закрытый `train_dir_tv23.py` (перенос на v2.3, 1.436°, md5 4d15bafbd08827057b95cb257aa7194a).
Вставки — ровно те же, что 29.10 добавляли голову геометрии в линию v1 (`2026-10-29_hit_geom/make_script.py`),
перенесённые дословно; плюс одна новая, про загрузку стартовых весов (п. 8).

Правила проекта: код закрытого эксперимента не правится, флагов «старое/новое» в него не добавляется.
Каждая вставка — с проверкой, что заменяемый кусок найден ровно один раз: изменится исходник — сборка
упадёт, а не соберёт тихо не то.

Что добавляется (и больше ничего):
  1. метки точки трека: R0_DIR, load_r0, split_of (в линии v2.3 их не было вообще);
  2. вторая голова по хитам: 2 числа на хит — продольная координата s̃ и расстояние до трека ρ;
  3. конкатенация её выхода к выходу aux-головы (форма возврата модели не меняется);
  4. cross_entropy вспомогательной головы берёт первые два столбца (их стало больше);
  5. сбор σ при размере выхода >= 4, а не == 4 (иначе колонка V_Med_уверенные50% станет nan);
  6. член потери по геометрии (--hit-geom <вес>), только на сигнальных хитах с меткой;
  7. флаг, сборка модели, подгрузка меток, шапка лога;
  8. загрузка стартовых весов: головы геометрии в них нет и быть не может, поэтому strict=True
     заменяется на проверку «не хватает ровно её ключей, лишних нет» — гарантия «нет тихо
     необученных весов», ради которой в закрытом коде стоял strict, остаётся в силе.
"""
import pathlib

SRC = pathlib.Path(__file__).with_name("src_train_dir_tv23.py").read_text(encoding="utf-8")
OUT = pathlib.Path(__file__).with_name("train_dir_hgtv23.py")


def sub(text, old, new, n=1):
    assert text.count(old) == n, f"куска нет или он не один ({text.count(old)}): {old[:70]!r}"
    return text.replace(old, new)


t = SRC

# --- 1. метки точки трека: их в линии v2.3 не было ------------------------------------------------
t = sub(t,
        "def fixed_val_set(size, seed=0):",
        "R0_DIR = \"/home/levos/experiments/2026-10-24_track_point\"\n"
        "\n"
        "\n"
        "def load_r0(split):\n"
        "    \"\"\"Метки точки трека, индексированные по eid события (NaN там, где метки нет). Шарды те же,\n"
        "    что у линии v1 (data_direction_cut), eid сквозные, поэтому таблица подходит без пересчёта.\"\"\"\n"
        "    d = np.load(f\"{R0_DIR}/r0_{split}.npz\")\n"
        "    return torch.from_numpy(d[\"r0\"].astype(np.float32))\n"
        "\n"
        "\n"
        "def split_of(batch):\n"
        "    \"\"\"Батчи обучения идут из train, валидация — из val; различаем по флагу на батче.\"\"\"\n"
        "    return \"val\" if getattr(batch, \"is_val\", False) else \"train\"\n"
        "\n"
        "\n"
        "def fixed_val_set(size, seed=0):")

# --- 2, 3. голова геометрии хита и её выход -------------------------------------------------------
t = sub(t,
        "                 aux_hit=False, nll=False, fc=\"last\", fc_period=0):",
        "                 aux_hit=False, nll=False, fc=\"last\", fc_period=0, hit_geom=False):")
t = sub(t,
        "        self.hit_head = (nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(), nn.Linear(512, 256),\n"
        "                                       nn.GELU(), nn.Linear(256, 2)) if aux_hit else None)",
        "        self.hit_head = (nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(), nn.Linear(512, 256),\n"
        "                                       nn.GELU(), nn.Linear(256, 2)) if aux_hit else None)\n"
        "        # геометрия хита относительно трека: продольная координата s (центрированная по событию)\n"
        "        # и расстояние до трека ρ, в единицах 30 м. Прямое «время активации хита» проверено и\n"
        "        # отвергнуто: оно на 98.7 % читается из входного времени (2026-10-29_hit_time).\n"
        "        self.geom_head = (nn.Sequential(nn.Linear(HIDDEN, 256), nn.GELU(),\n"
        "                                        nn.Linear(256, 2)) if hit_geom else None)")
t = sub(t,
        "            if self.hit_head is not None:\n"
        "                hit_outs.append(self.hit_head(h[:num_real]))",
        "            if self.hit_head is not None:\n"
        "                o_hit = self.hit_head(h[:num_real])\n"
        "                if self.geom_head is not None:\n"
        "                    o_hit = torch.cat([o_hit, self.geom_head(h[:num_real])], dim=1)\n"
        "                hit_outs.append(o_hit)")

# --- 4. cross_entropy — первые два столбца --------------------------------------------------------
t = sub(t,
        "            loss = loss + a.aux_hit * torch.stack([F.cross_entropy(o, batch.y) for o in hit_outs]).mean()",
        "            loss = loss + a.aux_hit * torch.stack([F.cross_entropy(o[:, :2], batch.y)\n"
        "                                                   for o in hit_outs]).mean()")

# --- 5. правка метрики σ --------------------------------------------------------------------------
t = sub(t,
        "            if outs[-1].size(1) == 4:",
        "            if outs[-1].size(1) >= 4:")

# --- 6. член потери по геометрии хита -------------------------------------------------------------
t = sub(t,
        "        opt.zero_grad(set_to_none=True)",
        "        if a.hit_geom > 0 and hit_outs is not None:\n"
        "            tgt = r0_table[split_of(batch)][batch.eid.cpu()].to(outs[-1].device)\n"
        "            ok = ~torch.isnan(tgt[:, 0])\n"
        "            tgt = torch.nan_to_num(tgt, nan=0.0)   # NaN у событий без метки не должен\n"
        "            # расходиться по среднему события даже через нулевой вес\n"
        "            m = (batch.y == 1) & ok[batch.batch]\n"
        "            if m.any():\n"
        "                std = NORM_STD.to(batch.x.device)\n"
        "                pos = (batch.x[:, 2:5] * std[1:4]).double()\n"
        "                nh = F.normalize(batch.n.double(), dim=1)[batch.batch]\n"
        "                dp = pos - tgt.double()[batch.batch]\n"
        "                s = (dp * nh).sum(1)\n"
        "                rho = (dp - s[:, None] * nh).norm(dim=1)\n"
        "                # t₀ события неизвестно, поэтому продольная координата центрируется по его\n"
        "                # сигнальным хитам; ρ центрировать не нужно, оно от начала отсчёта не зависит\n"
        "                w = m.double()\n"
        "                cnt = scatter(w, batch.batch, dim=0, dim_size=batch.num_graphs, reduce=\"sum\")\n"
        "                sm = scatter(s * w, batch.batch, dim=0, dim_size=batch.num_graphs,\n"
        "                             reduce=\"sum\") / cnt.clamp_min(1.0)\n"
        "                tg = torch.stack([(s - sm[batch.batch]) / 30.0, rho / 30.0], dim=1)\n"
        "                loss = loss + a.hit_geom * torch.stack(\n"
        "                    [F.smooth_l1_loss(o[:, 2:4].double()[m], tg[m]) for o in hit_outs]).mean()\n"
        "        opt.zero_grad(set_to_none=True)")

# --- 7. флаг, сборка модели, подгрузка меток, шапка лога ------------------------------------------
t = sub(t,
        "    ap.add_argument(\"--tag\", default=None)",
        "    ap.add_argument(\"--hit-geom\", type=float, default=0.0,\n"
        "                    help=\"вес плотной подсказки по хитам: s̃ и ρ относительно истинного трека\")\n"
        "    ap.add_argument(\"--tag\", default=None)")
t = sub(t,
        "                          aux_hit=a.aux_hit > 0, nll=a.nll, fc=fc, fc_period=fc_period).to(device)",
        "                          aux_hit=a.aux_hit > 0, nll=a.nll, fc=fc, fc_period=fc_period,\n"
        "                          hit_geom=a.hit_geom > 0).to(device)")
t = sub(t,
        "    os.makedirs(f\"{a.outdir}/checkpoints\", exist_ok=True)",
        "    assert not (a.hit_geom > 0 and a.aux_hit <= 0), \"--hit-geom живёт на голове aux-hit\"\n"
        "    r0_table = ({\"train\": load_r0(\"train\"), \"val\": load_r0(\"val\")}\n"
        "                if a.hit_geom > 0 else None)\n"
        "    os.makedirs(f\"{a.outdir}/checkpoints\", exist_ok=True)")
t = sub(t,
        "                f\"feat=v2.3 data_dir={a.data_dir} seed={a.seed}\\n\")",
        "                f\"hit_geom={a.hit_geom} feat=v2.3 data_dir={a.data_dir} seed={a.seed}\\n\")")

# --- 8. стартовые веса: головы геометрии в них нет и быть не может --------------------------------
t = sub(t,
        "        sd = torch.load(a.init_dir, map_location=\"cpu\")\n"
        "        model.load_state_dict(sd, strict=True)\n"
        "        print(f\"старт с весов {a.init_dir}\", flush=True)",
        "        sd = torch.load(a.init_dir, map_location=\"cpu\")\n"
        "        # strict не снимается вслепую: в стартовых весах обязана отсутствовать РОВНО голова\n"
        "        # геометрии (её там не было), лишних ключей быть не должно. Так гарантия закрытого\n"
        "        # кода — «никаких тихо необученных весов» — остаётся в силе и при новой голове.\n"
        "        miss, extra = model.load_state_dict(sd, strict=False)\n"
        "        assert not extra, f\"в стартовых весах лишние ключи: {extra}\"\n"
        "        assert all(k.startswith(\"geom_head.\") for k in miss), \\\n"
        "            f\"не хватает не только головы геометрии: {miss}\"\n"
        "        print(f\"старт с весов {a.init_dir}; случайно инициализировано ключей: {len(miss)} \"\n"
        "              f\"(голова геометрии)\", flush=True)")

OUT.write_text(t, encoding="utf-8")
print(f"собран {OUT.name}, строк {t.count(chr(10))}")
