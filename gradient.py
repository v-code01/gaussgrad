"""The Gaussian membership derivative, for the library's Gaussian or the un-halved one, without skfuzzy.

The Gaussian membership function is `gaussmf(x) = exp(-(x - mean)^2 / (2 sigma^2))`. Its partial
derivatives are `d/dmean = gaussmf * (x - mean) / sigma^2` and `d/dsigma = gaussmf * (x - mean)^2 /
sigma^3`. skfuzzy's `partial_dmf` gaussmf branch instead differentiates the un-halved Gaussian
`exp(-(x - mean)^2 / sigma^2)`, giving `(2/sigma^2) exp(-(x-m)^2/sigma^2) (x-m)` and `(2/sigma^3)
exp(-(x-m)^2/sigma^2) (x-m)^2`. This module computes both, so the correct one matches the derivative of
the library's `gaussmf` and the skfuzzy one does not, differing by a factor that varies with the point.
"""
from __future__ import annotations

import numpy as np


def gaussmf(x, mean, sigma):
    """The library's Gaussian membership: exp(-(x-mean)^2 / (2 sigma^2))."""
    return np.exp(-((x - mean) ** 2.0) / (2 * sigma ** 2.0))


def correct_partial(x, mean, sigma, param):
    """The derivative of gaussmf: matches the library's own membership function."""
    g = gaussmf(x, mean, sigma)
    if param == "mean":
        return g * (x - mean) / sigma ** 2
    return g * (x - mean) ** 2 / sigma ** 3


def skfuzzy_partial(x, mean, sigma, param):
    """The skfuzzy gaussmf branch: derivative of the un-halved Gaussian exp(-(x-m)^2 / sigma^2)."""
    e = np.exp(-((x - mean) ** 2) / sigma ** 2)
    if param == "mean":
        return (2.0 / sigma ** 2) * e * (x - mean)
    return (2.0 / sigma ** 3) * e * (x - mean) ** 2


if __name__ == "__main__":
    for x, mean, sigma in [(0.3, 1.0, 0.8), (2.2, 1.0, 0.8)]:
        for param in ("mean", "sigma"):
            c = correct_partial(np.array([x]), mean, sigma, param)[0]
            s = skfuzzy_partial(np.array([x]), mean, sigma, param)[0]
            print(f"x={x} d/d{param}: correct {c:+.5f}, skfuzzy {s:+.5f}  (ratio {s / c:.3f})")
