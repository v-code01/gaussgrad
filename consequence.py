"""The consequence, shown through the real skfuzzy partial_dmf against the real gaussmf.

The real gaussmf partial derivative from partial_dmf disagrees with the central difference of the real
gaussmf and with the closed-form derivative, by a factor that varies with the point, so it is a wrong
functional form rather than a rescalable convention. The sibling sigmf branch of the same function matches
its central difference. This module drives the real library so every number is skfuzzy's own output.
"""
from __future__ import annotations

import numpy as np
from skfuzzy.membership import gaussmf, sigmf
from skfuzzy.fuzzymath.fuzzy_ops import partial_dmf

POINTS = [(0.3, 1.0, 0.8), (2.2, 1.0, 0.8), (1.5, 0.5, 1.2)]


def _central(f, p, h=1e-6):
    return (f(p + h) - f(p - h)) / (2 * h)


def gaussmf_partial_wrong():
    """partial_dmf's gaussmf gradient disagrees with the derivative of the real gaussmf, ratio varying."""
    out = []
    for x, mean, sigma in POINTS:
        xa = np.array([x])
        for param in ("mean", "sigma"):
            if param == "mean":
                true = _central(lambda m: gaussmf(xa, m, sigma), mean)[0]
            else:
                true = _central(lambda sg: gaussmf(xa, mean, sg), sigma)[0]
            lib = partial_dmf(xa, "gaussmf", {"mean": mean, "sigma": sigma}, param)[0]
            out.append({"x": x, "param": param, "true": float(true), "partial_dmf": float(lib),
                        "ratio": float(lib / true)})
    ratios = [o["ratio"] for o in out]
    return {"rows": out, "all_wrong": all(abs(r - 1) > 0.1 for r in ratios),
            "ratio_varies_with_x": bool(max(ratios) - min(ratios) > 0.3)}


def sibling_sigmf_correct():
    """The sigmf branch of partial_dmf matches the central difference of the real sigmf."""
    xa = np.array([0.3])
    b, c = 1.0, 2.0
    true = _central(lambda cc: sigmf(xa, b, cc), c)[0]
    lib = partial_dmf(xa, "sigmf", {"b": b, "c": c}, "c")[0]
    return {"true": float(true), "partial_dmf": float(lib), "match": bool(np.isclose(true, lib, atol=1e-4))}


if __name__ == "__main__":
    g = gaussmf_partial_wrong()
    for r in g["rows"]:
        print(f"x={r['x']} d/d{r['param']}: true(gaussmf FD) {r['true']:+.5f}, "
              f"partial_dmf {r['partial_dmf']:+.5f}  (ratio {r['ratio']:.3f})")
    print(f"all gradients wrong: {g['all_wrong']}, ratio varies with x: {g['ratio_varies_with_x']}")
    s = sibling_sigmf_correct()
    print(f"\nsibling sigmf d/dc: true {s['true']:+.5f} vs partial_dmf {s['partial_dmf']:+.5f}, match {s['match']}")
