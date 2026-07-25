"""The Gaussian membership gradient computed for a different Gaussian than the library actually uses.

`partial_dmf` returns the partial derivative of a membership function with respect to one of its
parameters, and it must be the derivative of that membership function as the library defines it. The
library's `gaussmf` is `exp(-(x - mean)^2 / (2 sigma^2))`, with a `2 sigma^2` width. The gaussmf branch of
`partial_dmf` instead uses `exp(-(x - mean)^2 / sigma^2)`, a `sigma^2` width, with prefactors `2/sigma^2`
and `2/sigma^3`, which are the derivatives of the un-halved Gaussian `exp(-(x - mean)^2 / sigma^2)`. So the
returned gradient does not match the derivative of the library's own `gaussmf`, by a factor that varies
with the point. The sibling `sigmf` branch of the same function is correct.
"""
from __future__ import annotations

# skfuzzy/fuzzymath/fuzzy_ops.py, partial_dmf, gaussmf branch, 0.5.0 and current main (identical),
# lines 38-42 (main 826-830):
#
#     if partial_parameter == 'sigma':
#         result = ((2. / sigma**3) * np.exp(-(((x - mean)**2) / (sigma)**2)) * (x - mean)**2)
#     elif partial_parameter == 'mean':
#         result = ((2. / sigma**2) * np.exp(-(((x - mean)**2) / (sigma)**2)) * (x - mean))
GAUSSMF_PARTIAL_USES_SIGMA_SQUARED_WIDTH = True          # exp(-(x-m)^2 / sigma^2)

# The library's gaussmf (skfuzzy/membership/generatemf.py) has the 2 sigma^2 width:
#
#     return np.exp(-((x - mean)**2.) / (2 * sigma**2.))
GAUSSMF_ITSELF_USES_TWO_SIGMA_SQUARED_WIDTH = True

# The correct derivatives of gaussmf = exp(-(x-m)^2 / (2 sigma^2)):
#
#     d/dmean  = gaussmf * (x - mean) / sigma^2
#     d/dsigma = gaussmf * (x - mean)^2 / sigma^3
CORRECT_DMEAN_IS_GAUSSMF_TIMES_XM_OVER_SIGMA_SQ = True

# The sibling sigmf branch of partial_dmf is correct, so the machinery is sound and only the gaussmf
# branch derives the wrong Gaussian.
SIBLING_SIGMF_PARTIAL_IS_CORRECT = True
