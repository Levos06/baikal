# Проверка перестановки шама ДО запуска — та же логика, что в train_dir_tres_sham.py
import torch

# биективность: мультожество значений сохраняется ровно
tt = torch.randn(10_000, dtype=torch.float64)
g = torch.Generator().manual_seed(0)
perm = torch.randperm(tt.numel(), generator=g)
assert sorted(tt.tolist()) == sorted(tt[perm].tolist()), "перестановка не биективна"
print("биективность: ок (мультимножество значений сохранено)")

# воспроизводимость: тот же генератор — та же перестановка
g2 = torch.Generator().manual_seed(0)
perm2 = torch.randperm(tt.numel(), generator=g2)
assert torch.equal(perm, perm2), "не воспроизводится по зерну"
g3 = torch.Generator().manual_seed(1)
perm3 = torch.randperm(tt.numel(), generator=g3)
assert not torch.equal(perm, perm3), "разные зерна дают одну перестановку"
print("воспроизводимость: ок (зерно 0 совпало, зерно 1 другое)")

# доля хитов, получивших значение родного события, на батче из 48 событий по 100 хитов
ev = torch.arange(48).repeat_interleave(100)
same_event = (ev[perm] == ev).float().mean().item()
print(f"доля значений родного события: {same_event:.4f} (ожидалось ~1/48 = {1/48:.4f})")
assert abs(same_event - 1 / 48) < 0.002, "доля родных значений не похожа на 1/48"

# среднее и дисперсия цели не меняются (распределение то же)
assert abs(tt.mean().item() - tt[perm].mean().item()) < 1e-12
print("среднее цели не изменилось: ок")
print("ВСЕ ПОРОГИ ПРОЙДЕНЫ")
