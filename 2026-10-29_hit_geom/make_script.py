#!/usr/bin/env python3
"""Сборка train_dir_hitgeom.py из закрытого train_dir_r0_fix.py (28.10).

Правила проекта: код закрытого эксперимента не правится, флагов «старое/новое» в него не добавляется.
Поэтому новый скрипт собирается копией с перечисленными ниже вставками, каждая — с проверкой, что
заменяемый кусок найден ровно один раз. Если исходник изменится, сборка упадёт, а не соберёт тихо не то.

Что добавляется (и больше ничего):
  1. вторая голова по хитам: 2 числа на хит — продольная координата s̃ и расстояние до трека ρ;
  2. член потери по ней (--hit-geom <вес>), только на сигнальных хитах;
  3. метки r₀/n подгружаются и при --hit-geom (раньше только при --r0-weight);
  4. cross_entropy вспомогательной головы берёт первые два столбца (их стало больше);
  5. перенесена правка метрики: сбор σ при размере выхода >= 4, а не == 4 (дефект найден 29.10,
     из-за него колонка V_Med_уверенные50% была nan во всех прогонах с головой точки);
  6. в шапку лога пишется hit_geom.
"""
import pathlib

SRC = pathlib.Path(__file__).with_name("src_train_dir_r0_fix.py").read_text(encoding="utf-8")
OUT = pathlib.Path(__file__).with_name("train_dir_hitgeom.py")


def sub(text, old, new, n=1):
    assert text.count(old) == n, f"куска нет или он не один ({text.count(old)}): {old[:70]!r}"
    return text.replace(old, new)


t = SRC

# --- 1. голова по хитам: s̃ и ρ -------------------------------------------------------------------
t = sub(t,
        "                 nll=False, fc=\"last\", fc_period=0, phys_edges=False, predict_r0=False):",
        "                 nll=False, fc=\"last\", fc_period=0, phys_edges=False, predict_r0=False,\n"
        "                 hit_geom=False):")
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

# --- 4. cross_entropy — первые два столбца -------------------------------------------------------
t = sub(t,
        "            loss = loss + a.aux_hit * torch.stack([F.cross_entropy(o, batch.y) for o in hit_outs]).mean()",
        "            loss = loss + a.aux_hit * torch.stack([F.cross_entropy(o[:, :2], batch.y)\n"
        "                                                   for o in hit_outs]).mean()")

# --- 5. правка метрики σ -------------------------------------------------------------------------
t = sub(t,
        "            if outs[-1].size(1) == 4:",
        "            if outs[-1].size(1) >= 4:")

# --- 2. член потери по геометрии хита ------------------------------------------------------------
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

# --- флаг, сборка модели, метки, шапка лога ------------------------------------------------------
t = sub(t,
        "    ap.add_argument(\"--r0-weight\", type=float, default=0.0,",
        "    ap.add_argument(\"--hit-geom\", type=float, default=0.0,\n"
        "                    help=\"вес плотной подсказки по хитам: s̃ и ρ относительно истинного трека\")\n"
        "    ap.add_argument(\"--r0-weight\", type=float, default=0.0,")
t = sub(t,
        "                          fc=fc, fc_period=fc_period, phys_edges=a.phys_edges,\n"
        "                          predict_r0=a.r0_weight > 0).to(device)",
        "                          fc=fc, fc_period=fc_period, phys_edges=a.phys_edges,\n"
        "                          predict_r0=a.r0_weight > 0, hit_geom=a.hit_geom > 0).to(device)")
t = sub(t,
        "    r0_table = {\"train\": load_r0(\"train\"), \"val\": load_r0(\"val\")} if a.r0_weight > 0 else None",
        "    assert not (a.hit_geom > 0 and a.aux_hit <= 0), \"--hit-geom живёт на голове aux-hit\"\n"
        "    r0_table = ({\"train\": load_r0(\"train\"), \"val\": load_r0(\"val\")}\n"
        "                if (a.r0_weight > 0 or a.hit_geom > 0) else None)")
t = sub(t,
        "                f\"r0_weight={a.r0_weight} seed={a.seed}\\n\")",
        "                f\"r0_weight={a.r0_weight} hit_geom={a.hit_geom} seed={a.seed}\\n\")")

OUT.write_text(t, encoding="utf-8")
print(f"собран {OUT.name}, строк {t.count(chr(10))}")
