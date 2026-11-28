"""Проверка train_dir_v23.py до запуска: признаки, перенос весов, проход и градиенты. CPU, один батч.

Что именно проверяется:
1. признаков хита 26 (v2.3), с --centered 30; признаков ребра 9;
2. веса базы v2.3 грузятся в ядро без подгонки форм — энкодер и слои ядра совпадают ПОБИТНО,
   а голова сигнал/шум оказалась во вспомогательной голове по хитам;
3. вспомогательная голова на старте даёт ровно те же вероятности, что сама база (значит перенос
   осмысленный, а не просто совпадение форм);
4. один проход вперёд и назад: мастер-вершин по одной на событие, градиент дошёл до энкодера и ядра.
Запуск: python3 smoke_v23.py
"""
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/levos/experiments/2026-10-24_direction_v23")
import train_dir_v23 as D  # noqa: E402

TAG = "fclast_L2_N3_v23_s0"
dev = torch.device("cpu")

ds = D.DirDataset("val")
loader = torch.utils.data.DataLoader(ds, batch_size=None)
batch = next(iter(torch.utils.data.DataLoader(
    [D.with_k_edges(e) for e in torch.load(sorted(__import__("glob").glob(
        D.DATA_DIR + "/val/*.pt"))[0], weights_only=False)[:12]],
    batch_size=12, collate_fn=__import__("torch_geometric").data.Batch.from_data_list)))

sn = D.load_signal_noise(TAG, dev)
print("база v2.3 загружена; входов у неё", sn.enc[0].in_features)

for centered in (False, True):
    m = D.DirLoopedMPNN(2, 3, in_ch=D.IN_DIM + 4 if centered else D.IN_DIM,
                        aux_hit=True, nll=True, fc="last").to(dev)
    m.load_state_dict(D.init_state(m, sn.state_dict()))
    b = D.featurize(batch.clone())
    if centered:
        b = D.add_centered(b)
    print(f"\n--- centered={centered}: признаков хита {b.x.size(1)}")
    assert b.x.size(1) == (D.IN_DIM + 4 if centered else D.IN_DIM)

    x_f, ei_f, b_h, n_r = D.append_master_vertex(b)
    print("признаков ребра", D.edge_feats(x_f, ei_f).size(1))
    assert D.edge_feats(x_f, ei_f).size(1) == 9

    # перенос весов: ядро и энкодер побитно, голова сигнал/шум — во вспомогательной голове
    same_core = all(torch.equal(dict(m.named_parameters())[k], v)
                    for k, v in sn.named_parameters() if k.startswith("core."))
    enc_ok = torch.equal(m.enc[0].weight[:, :D.IN_DIM], sn.enc[0].weight)
    hit_ok = all(torch.equal(dict(m.named_parameters())["hit_" + k], v)
                 for k, v in sn.named_parameters() if k.startswith("head."))
    pad_zero = bool((m.enc[0].weight[:, D.IN_DIM:] == 0).all()) if centered else True
    print(f"ядро побитно: {same_core}; энкодер: {enc_ok}; нули в лишних входах: {pad_zero}; "
          f"голова с/ш -> hit_head: {hit_ok}")
    assert same_core and enc_ok and hit_ok and pad_zero

    outs, hit_outs = m(x_f, ei_f, n_r, b_h)
    assert outs[0].size(0) == b.num_graphs, "мастер-вершин должно быть по одной на событие"
    print("выход:", tuple(outs[-1].shape), "проходов", len(outs))

    if not centered:   # сравнение с базой осмысленно только там, где вход тот же
        with torch.no_grad():
            p_sn = F.softmax(sn(x_f, ei_f, n_r, return_all=True, batch_hits=b_h)[-1], dim=1)[:, 1]
            p_our = F.softmax(hit_outs[-1], dim=1)[:, 1]
        d = (p_sn - p_our).abs().max().item()
        print(f"вспомогательная голова против базы: макс |Δp| = {d:.2e}")
        assert d < 1e-5, "перенос головы сигнал/шум не воспроизводит базу"

    loss = D.angle_rad(outs[-1][:, :3], b.n).mean()
    loss.backward()
    grads = {n: p.grad for n, p in m.named_parameters() if p.grad is not None}
    enc_g = any(k.startswith("enc.") for k in grads)
    core_g = sum(k.startswith("core.") for k in grads)
    print(f"градиент: тензоров {len(grads)}, энкодер {enc_g}, слоёв ядра {core_g}, "
          f"потеря {torch.rad2deg(loss).item():.1f}°")
    assert enc_g and core_g > 0

print("\nвсё сошлось")
