"""Расчёт SAGE независимыми блоками с сохранением промежуточных результатов."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sage


def sage_blocks(predict, x, y, background, model_text, seed, tol=0.025, max_blocks=24):
    """Возвращает оценки, ошибки Монте-Карло и историю сходимости."""
    block = 4096
    imputer = sage.MarginalImputer(predict, background)
    path = Path(f"sage_{len(background)}.npz")
    digest = sha256(f"{seed}:{block}:{model_text}".encode())
    for a in (x, y, background):
        digest.update(a.tobytes())
    key = digest.hexdigest()

    values, errors, times = [], [], []
    if path.exists():
        with np.load(path) as saved:
            if key == saved["key"].item():
                values, errors, times = (list(saved[k]) for k in ("values", "errors", "times"))

    history = []
    for i in range(max_blocks):
        if i >= len(values):
            estimator = sage.PermutationEstimator(
                imputer, "mse", n_jobs=1, random_state=seed + i + 1
            )
            start = perf_counter()
            result = estimator(x, y, batch_size=256, n_permutations=block,
                               detect_convergence=False, bar=False)
            times.append(perf_counter() - start)
            values.append(result.values)
            errors.append(result.std)
            # Сначала записываем целый блок, затем заменяем предыдущий файл.
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, key=key, values=values, errors=errors, times=times)
            tmp.replace(path)

        # У всех блоков один размер. Объединяем первые и вторые моменты.
        n = i + 1
        mean = np.mean(values[:n], axis=0)
        variance = block * np.mean(np.square(errors[:n]), axis=0) + np.var(values[:n], axis=0)
        se = np.sqrt(variance / (block * n))
        ratio = se.max() / max(np.ptp(mean), 1e-12)
        history.append((block * n, sum(times[:n]), ratio))
        if ratio < tol:
            break

    return mean, se, pd.DataFrame(history, columns=["Перестановки", "Секунды", "Отношение"])
