"""How often OPERA beats vanilla as random dropout grows: the paper's headline numbers (abstract, Section 6.5).

    python scripts/count_wins.py

A cell is one dataset x backbone pair with five paired seeds. OPERA wins it when its seed-mean metric is better than
vanilla's. The last two rows give how much lower OPERA's MSE is (geometric mean over cells; negative = higher).
"""
import numpy as np

import make_classification_grid as cls
from make_appendix_severity import BACKBONES, IRREGULAR, REGULAR, SEEDS, load

CONDITIONS = ["identity"] + [f"random_dropout:{p / 10:.1f}" for p in range(1, 8)]


def forecasting():
    cells, _ = load("results/sweep")
    ratio = {k: np.array([np.mean([o[s][c] for s in SEEDS]) / np.mean([v[s][c] for s in SEEDS]) for c in CONDITIONS])
             for k, (v, o) in cells.items()}
    lower = lambda group: 100 * (1 - np.exp(np.mean([np.log(r) for (_, b), r in ratio.items() if b in group], axis=0)))
    return len(ratio), sum(r < 1 for r in ratio.values()), lower(IRREGULAR), lower(REGULAR)


def classification():
    raw, wins, n = cls.load(), np.zeros(len(CONDITIONS), int), 0
    for ds, (metric, _) in cls.CLS.items():
        for bb in BACKBONES:
            v, o = raw.get((ds, bb, "vanilla"), {}), raw.get((ds, bb, "opera"), {})
            if sorted(v) == sorted(o) == SEEDS:
                n += 1
                wins += [np.mean([o[s][c][metric] - v[s][c][metric] for s in SEEDS]) > 0 for c in CONDITIONS]
    return n, wins


if __name__ == "__main__":
    n_fc, wins_fc, irregular, regular = forecasting()
    n_cls, wins_cls = classification()
    row = lambda name, xs, f: print(f"{name:34s}" + "".join(f"{x:>8{f}}" for x in xs))
    row("random dropout", ["clean"] + [c.split(":")[1] for c in CONDITIONS[1:]], "s")
    row(f"forecasting wins (of {n_fc})", wins_fc, "d")
    row(f"classification wins (of {n_cls})", wins_cls, "d")
    row("MSE lower by, irregular (%)", irregular, ".1f")
    row("MSE lower by, regular-grid (%)", regular, ".1f")
