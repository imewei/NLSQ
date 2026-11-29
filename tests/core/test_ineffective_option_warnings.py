"""Options that have no effect must say so, once, at the caller's line."""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from nlsq import HybridStreamingConfig, curve_fit, curve_fit_large, fit
from nlsq.result.optimize_warning import OptimizeWarning

X = np.linspace(0, 4, 80)
Y = 2 * np.exp(-0.7 * X) + 0.01 * np.random.default_rng(0).normal(size=80)
P0 = [1.5, 0.5]
BOUNDS = ([0.0, 0.0], [10.0, 5.0])


def _model(x, a, b):
    return a * jnp.exp(-b * x)


def _record(call, needle):
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        call()
    return [w for w in records if needle in str(w.message)]


ROUTES = [
    (curve_fit, {}),
    (curve_fit, {"stability": "auto"}),
    (curve_fit, {"auto_bounds": True}),
    (curve_fit, {"multistart": True, "n_starts": 2, "bounds": BOUNDS}),
    (curve_fit, {"fallback": True}),
    (
        curve_fit,
        {"fallback": True, "multistart": True, "n_starts": 2, "bounds": BOUNDS},
    ),
    (curve_fit, {"method": "cmaes", "bounds": BOUNDS}),
    (curve_fit, {"method": "auto", "bounds": BOUNDS}),
    (curve_fit, {"method": "hybrid_streaming"}),
    (curve_fit_large, {}),
    (curve_fit_large, {"method": "hybrid_streaming"}),
    (fit, {}),
    (fit, {"workflow": "auto_global", "bounds": BOUNDS}),
    (fit, {"workflow": "hpc", "bounds": BOUNDS}),
]


@pytest.mark.parametrize(("entry", "kwargs"), ROUTES)
def test_svd_limit_warns_once(entry, kwargs):
    hits = _record(
        lambda: entry(_model, X, Y, p0=P0, max_jacobian_elements_for_svd=5, **kwargs),
        "max_jacobian_elements_for_svd",
    )
    assert len(hits) == 1, [str(w.message) for w in hits]
    assert issubclass(hits[0].category, UserWarning)
    assert hits[0].filename == __file__


@pytest.mark.parametrize(("entry", "kwargs"), ROUTES)
def test_default_svd_limit_is_silent(entry, kwargs):
    assert not _record(
        lambda: entry(_model, X, Y, p0=P0, **kwargs), "max_jacobian_elements_for_svd"
    )


def test_curve_fit_svd_limit_warning_class():
    with pytest.warns(OptimizeWarning, match="max_jacobian_elements_for_svd"):
        curve_fit(_model, X, Y, p0=P0, max_jacobian_elements_for_svd=5)


@pytest.mark.parametrize("name", ["warmup_lr_refinement", "warmup_lr_careful"])
def test_deprecated_warmup_rate_warns(name):
    hits = _record(lambda: HybridStreamingConfig(**{name: 5e-6}), name)
    assert [w.category for w in hits] == [FutureWarning]
    assert hits[0].filename == __file__


@pytest.mark.parametrize(
    "preset",
    [
        "aggressive",
        "conservative",
        "memory_optimized",
        "with_multistart",
        "defense_strict",
        "defense_relaxed",
        "defense_disabled",
        "scientific_default",
    ],
)
def test_presets_set_no_deprecated_rate(preset):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        HybridStreamingConfig()
        getattr(HybridStreamingConfig, preset)()


def test_fit_with_deprecated_rate_warns_once():
    """The library copies the config to apply gtol; that must not warn again."""

    def run():
        config = HybridStreamingConfig(warmup_lr_careful=5e-5, verbose=0)
        fit(_model, X, Y, p0=P0, workflow=config, gtol=1e-6)

    hits = _record(run, "warmup_lr_careful")
    assert [w.filename for w in hits] == [__file__]


@pytest.mark.parametrize("entry", [curve_fit, curve_fit_large])
def test_deprecated_rate_keyword_warns_once_at_callers_line(entry):
    hits = _record(
        lambda: entry(
            _model,
            X,
            Y,
            p0=P0,
            method="hybrid_streaming",
            warmup_lr_careful=5e-5,
            verbose=0,
        ),
        "warmup_lr_careful",
    )
    assert [w.filename for w in hits] == [__file__]
