"""Tests: skfuzzy partial_dmf differentiates the wrong Gaussian for gaussmf; sibling sigmf is correct."""
import numpy as np

from gradient import correct_partial, gaussmf, skfuzzy_partial
from consequence import gaussmf_partial_wrong, sibling_sigmf_correct


def _central(f, p, h=1e-6):
    return (f(p + h) - f(p - h)) / (2 * h)


def test_model_correct_matches_gaussmf_derivative():
    x, mean, sigma = np.array([0.3]), 1.0, 0.8
    fd = _central(lambda m: gaussmf(x, m, sigma), mean)[0]
    assert np.isclose(correct_partial(x, mean, sigma, "mean")[0], fd, atol=1e-6)


def test_model_skfuzzy_disagrees():
    x, mean, sigma = np.array([0.3]), 1.0, 0.8
    fd = _central(lambda m: gaussmf(x, m, sigma), mean)[0]
    assert not np.isclose(skfuzzy_partial(x, mean, sigma, "mean")[0], fd, atol=1e-3)


def test_model_ratio_varies_with_x():
    # a wrong functional form, not a constant rescaling: the ratio changes with x
    def ratio(xv):
        x = np.array([xv])
        return skfuzzy_partial(x, 1.0, 0.8, "mean")[0] / correct_partial(x, 1.0, 0.8, "mean")[0]
    assert abs(ratio(0.3) - ratio(2.2)) > 0.3


def test_real_gaussmf_partial_wrong():
    g = gaussmf_partial_wrong()
    assert g["all_wrong"] is True
    assert g["ratio_varies_with_x"] is True


def test_real_sibling_sigmf_correct():
    assert sibling_sigmf_correct()["match"] is True


def test_excerpt_flags():
    from excerpt import (CORRECT_DMEAN_IS_GAUSSMF_TIMES_XM_OVER_SIGMA_SQ,
                         GAUSSMF_ITSELF_USES_TWO_SIGMA_SQUARED_WIDTH,
                         GAUSSMF_PARTIAL_USES_SIGMA_SQUARED_WIDTH)
    assert GAUSSMF_PARTIAL_USES_SIGMA_SQUARED_WIDTH is True
    assert GAUSSMF_ITSELF_USES_TWO_SIGMA_SQUARED_WIDTH is True
    assert CORRECT_DMEAN_IS_GAUSSMF_TIMES_XM_OVER_SIGMA_SQ is True


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"\nall {len(fns)} tests passed")
