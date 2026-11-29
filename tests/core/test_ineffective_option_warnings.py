"""Options that have no effect must say so, once, at the caller's line."""

import dataclasses
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from nlsq import (
    HybridStreamingConfig,
    LDMemoryConfig,
    curve_fit,
    curve_fit_large,
    fit,
)
from nlsq.result.optimize_warning import OptimizeWarning
from nlsq.streaming.hybrid_config import replace_config

X = np.linspace(0, 4, 80)
Y = 2 * np.exp(-0.7 * X) + 0.01 * np.random.default_rng(0).normal(size=80)
P0 = [1.5, 0.5]
BOUNDS = ([0.0, 0.0], [10.0, 5.0])
# a memory budget this small sends every fit() workflow to streaming
STREAM = {"memory_limit_gb": 1e-6}
HYBRID_ROUTES = [
    {"workflow": HybridStreamingConfig(verbose=0)},
    {"workflow": "auto", **STREAM},
    {"workflow": "auto_global", "bounds": BOUNDS, **STREAM},
    {"workflow": "hpc", "bounds": BOUNDS, **STREAM},
]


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
    pytest.param(
        curve_fit, {"method": "cmaes", "bounds": BOUNDS}, marks=pytest.mark.slow
    ),
    (curve_fit, {"method": "auto", "bounds": BOUNDS}),
    (curve_fit, {"method": "hybrid_streaming"}),
    (curve_fit_large, {}),
    (curve_fit_large, {"method": "hybrid_streaming"}),
    (fit, {}),
    (fit, {"workflow": "auto_global", "bounds": BOUNDS}),
    (fit, {"workflow": "hpc", "bounds": BOUNDS}),
    (fit, {"workflow": LDMemoryConfig()}),
    *(pytest.param(fit, kw, marks=pytest.mark.slow) for kw in HYBRID_ROUTES),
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


class _EngineReached(Exception):
    """Ends a call once every option has been looked at, before the slow fit."""


def _warnings_before_the_engine(monkeypatch, call, needle):
    def engine(*_args, **_kwargs):
        raise _EngineReached

    monkeypatch.setattr("nlsq.streaming.strategy.build_large_strategy", engine)

    def run():
        with pytest.raises(_EngineReached):
            call()

    return _record(run, needle)


@pytest.mark.parametrize("route", HYBRID_ROUTES)
def test_hybrid_route_reports_unknown_option(route, monkeypatch):
    hits = _warnings_before_the_engine(
        monkeypatch,
        lambda: fit(_model, X, Y, p0=P0, totally_bogus=3, **route),
        "totally_bogus",
    )
    assert [(w.category, w.filename) for w in hits] == [(OptimizeWarning, __file__)]


@pytest.mark.parametrize("route", HYBRID_ROUTES)
def test_hybrid_route_is_silent_about_options_it_honours(route, monkeypatch):
    extra = {"goal": "quality", "callback": None, "verbose": 0, "check_finite": True}
    if route["workflow"] == "hpc":
        extra.update(checkpoint_interval=5, run_id="r", model_id="m")
    assert not _warnings_before_the_engine(
        monkeypatch,
        lambda: fit(_model, X, Y, p0=P0, **route, **extra),
        "streaming workflow ignores",
    )


def test_replaced_config_warns_at_each_callers_line():
    base = HybridStreamingConfig()
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("default")
        dataclasses.replace(base, warmup_lr_careful=2e-5)
        dataclasses.replace(base, warmup_lr_careful=3e-5)
    assert [w.filename for w in records] == [__file__, __file__]
    assert records[0].lineno != records[1].lineno


def test_failed_copy_does_not_silence_later_deprecation_warnings():
    with pytest.raises(ValueError):
        replace_config(HybridStreamingConfig(), chunk_size=-1)
    with pytest.warns(FutureWarning, match="warmup_lr_careful"):
        HybridStreamingConfig(warmup_lr_careful=5e-5)


@pytest.mark.parametrize(
    ("entry", "kwargs"),
    [
        (curve_fit, {"method": "hybrid_streaming", "timeit": True, "verbose": 0}),
        (curve_fit, {"method": "auto", "bounds": BOUNDS, "timeit": True, **STREAM}),
        (fit, {"workflow": HybridStreamingConfig(verbose=0), "stability": "auto"}),
    ],
)
def test_ignored_option_warning_points_at_the_caller(entry, kwargs, monkeypatch):
    hits = _warnings_before_the_engine(
        monkeypatch, lambda: entry(_model, X, Y, p0=P0, **kwargs), "hybrid"
    )
    assert hits
    assert {w.filename for w in hits} == {__file__}


def test_timeit_with_multistart_on_streaming_returns_a_result():
    with pytest.warns(UserWarning, match="timeit"):
        result = curve_fit(
            _model,
            X,
            Y,
            p0=P0,
            bounds=BOUNDS,
            method="auto",
            timeit=True,
            multistart=True,
            n_starts=2,
            verbose=0,
            **STREAM,
        )
    np.testing.assert_allclose(result.popt, [2.0, 0.7], rtol=0.05)
