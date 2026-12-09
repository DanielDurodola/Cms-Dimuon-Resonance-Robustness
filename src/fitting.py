import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr, expit

def fit_resonance(masses, config, model):

    low, high, ref, nbins = config

    edges = np.linspace(
        low, high, nbins + 1
    )

    y = np.histogram(masses, edges)[0]

    x = (edges[:-1] + edges[1:]) / 2

    z = (x - ref) / (high - low)

    background = max(np.median(y), 1)

    p0 = [
        max(y.sum() * 0.15, 1),
        ref,
        0.025,
        np.log(background),
        0.0
    ]

    lower = [
        0,
        ref - 0.035,
        0.002,
        -15,
        -20
    ]

    upper = [
        max(y.sum() * 2, 1),
        ref + 0.035,
        0.08,
        20,
        20
    ]

    if model == "quadratic":

        p0 += [0.0]
        lower += [-30]
        upper += [30]

    elif model == "step":

        p0 += [0.5, ref - 0.02, 0.01]

        lower += [-5, low, 0.002]

        upper += [5, high, 0.06]

    def components(p):

        signal = p[0] * (
            ndtr((edges[1:] - p[1]) / p[2])
            - ndtr((edges[:-1] - p[1]) / p[2])
        )

        log_bg = p[3] + p[4] * z

        if model == "quadratic":
            log_bg += p[5] * z**2

        elif model == "step":
            log_bg += p[5] * expit(
                (x - p[6]) / p[7]
            )

        bg = np.exp(
            np.clip(log_bg, -30, 30)
        )

        return signal, bg

    def residuals(p):

        signal, bg = components(p)

        expected = np.maximum(
            signal + bg, 1e-10
        )

        term = expected - y

        positive = y > 0

        term[positive] += (
            y[positive]
            * np.log(
                y[positive] / expected[positive]
            )
        )

        return (
            np.sign(y - expected)
            * np.sqrt(
                2 * np.maximum(term, 0)
            )
        )

    fit = least_squares(
        residuals,
        p0,
        bounds=(lower, upper),
        max_nfev=3000
    )

    signal, bg = components(fit.x)

    deviance = np.sum(fit.fun**2)

    dof = len(y) - len(fit.x)

    aic = deviance + 2 * len(fit.x)

    return {
        "success": fit.success,
        "boundary_hit": bool(
            np.any(fit.active_mask != 0)
        ),
        "mass": fit.x[1],
        "width": fit.x[2],
        "signal_yield": signal.sum(),
        "background_yield": bg.sum(),
        "deviance": deviance,
        "dof": dof,
        "aic": aic,
        "edges": edges,
        "observed": y,
        "signal": signal,
        "background": bg
    }
