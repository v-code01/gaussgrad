# gaussgrad

scikit-fuzzy's `partial_dmf` returns the partial derivative of a membership function with respect to one of
its parameters, and it must be the derivative of that membership function as the library defines it. The
library's `gaussmf` is `exp(-(x - mean)^2 / (2 sigma^2))`, with a `2 sigma^2` width. The gaussmf branch of
`partial_dmf` instead differentiates `exp(-(x - mean)^2 / sigma^2)`, a `sigma^2` width, giving prefactors
`2/sigma^2` and `2/sigma^3`. So the returned gradient is not the derivative of the library's own `gaussmf`;
it is off by a factor that varies with the point, so no rescaling reconciles them. The sibling `sigmf`
branch of the same function is correct.

## The code

`scikit-fuzzy`, `skfuzzy/fuzzymath/fuzzy_ops.py`, `partial_dmf`, gaussmf branch, 0.5.0 and current `main`
(identical), lines 38-42 (main 826-830):

```python
if partial_parameter == 'sigma':
    result = ((2. / sigma**3) * np.exp(-(((x - mean)**2) / (sigma)**2)) * (x - mean)**2)
elif partial_parameter == 'mean':
    result = ((2. / sigma**2) * np.exp(-(((x - mean)**2) / (sigma)**2)) * (x - mean))
```

The exponential uses `sigma**2`, but `gaussmf` (`skfuzzy/membership/generatemf.py`) uses `2 * sigma**2`:

```python
return np.exp(-((x - mean)**2.) / (2 * sigma**2.))
```

The correct derivatives of `gaussmf` are `d/dmean = gaussmf * (x - mean) / sigma^2` and
`d/dsigma = gaussmf * (x - mean)^2 / sigma^3`. The fix is to differentiate the halved-width Gaussian the
library actually uses.

## What it does

The Gaussian membership derivative from `partial_dmf` against the derivative of the real `gaussmf`, checked
by central difference:

```
x=0.3 d/dmean: true(gaussmf FD) -0.74587, partial_dmf -1.01728  (ratio 1.364)
x=0.3 d/dsigma: true(gaussmf FD) +0.65264, partial_dmf +0.89012  (ratio 1.364)
x=2.2 d/dmean: true(gaussmf FD) +0.60872, partial_dmf +0.39525  (ratio 0.649)
x=2.2 d/dsigma: true(gaussmf FD) +0.91309, partial_dmf +0.59287  (ratio 0.649)
x=1.5 d/dmean: true(gaussmf FD) +0.49073, partial_dmf +0.69354  (ratio 1.413)
x=1.5 d/dsigma: true(gaussmf FD) +0.40894, partial_dmf +0.57795  (ratio 1.413)
all gradients wrong: True, ratio varies with x: True

sibling sigmf d/dc: true -0.11108 vs partial_dmf -0.11108, match True
```

The `partial_dmf` gaussmf gradient disagrees with the central difference of the real `gaussmf` at every
point, and the ratio changes from `1.364` to `0.649` to `1.413` as the point moves, so it is a wrong
functional form, not a constant convention. The sibling `sigmf` branch of the same function matches its
central difference, isolating the fault to the gaussmf branch, which differentiates a Gaussian the library
never uses.

## Scope

`partial_dmf` is a public, documented function whose sole purpose is computing membership-parameter
gradients, and it computes them wrong for `gaussmf`, the most common membership function, on its default
path with standard input. The failure is silent: a plausible gradient is returned, so any gradient-based
tuning of a Gaussian membership function, gradient descent or an adaptive neuro-fuzzy system, moves along
the wrong direction and scale. The error is a wrong Gaussian width, not floating-point round-off, and the
sibling `sigmf` branch is correct. The fix is to differentiate `exp(-(x - mean)^2 / (2 sigma^2))`.

## Layout

- `excerpt.py`: the gaussmf branch and the `gaussmf` definition quoted with the flags that name the fault,
  and the correct derivatives.
- `gradient.py`: the Gaussian membership derivative for the library's Gaussian or the un-halved one, so the
  correct form matches the `gaussmf` derivative and the skfuzzy form does not.
- `consequence.py`: the real `partial_dmf` against the central difference of the real `gaussmf`, the
  varying ratio, and the correct sibling `sigmf`.
- `test_gaussgrad.py`: the model correct form matches the `gaussmf` derivative and skfuzzy disagrees with a
  point-varying ratio, the real gaussmf gradient is wrong, and the sibling `sigmf` is correct.

## Reproduce

```
python gradient.py
python consequence.py
python test_gaussgrad.py
```

The gaussmf branch is quoted from current `main`; the gradients are produced by the real `partial_dmf`
against the real `gaussmf`. The fix is to differentiate the `2 sigma^2` Gaussian the library uses.
