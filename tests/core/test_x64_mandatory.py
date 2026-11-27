"""64-bit precision is mandatory: it is restored if switched off, and narrow
float input is widened before NLSQ computes on it."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.sparse import csr_matrix

import nlsq
import nlsq.global_optimization as go
from nlsq.config import require_x64, to_float64
from nlsq.core.loss_functions import LossFunctionsJIT
from nlsq.core.sparse_jacobian import SparseJacobianComputer, _real_to_float64
from nlsq.diagnostics import DiagnosticsConfig, GradientMonitor
from nlsq.global_optimization import CMAESOptimizer, MultiStartOrchestrator
from nlsq.global_optimization.config import GlobalOptimizationConfig
from nlsq.global_optimization.tournament import TournamentSelector
from nlsq.precision.parameter_estimation import estimate_initial_parameters
from nlsq.precision.parameter_normalizer import (
    NormalizedModelWrapper,
    ParameterNormalizer,
)
from nlsq.stability.guard import solve_with_cholesky_fallback
from nlsq.stability.svd_fallback import compute_svd_with_fallback
from nlsq.streaming.exact_lm import exact_lm_fit
from nlsq.streaming.large_dataset import LDMemoryConfig
from nlsq.streaming.specs import Chunked, Exact
from nlsq.streaming.strategy import normalize_p0_bounds
from nlsq.utils.diagnostics import ConvergenceMonitor, OptimizationDiagnostics

X = np.linspace(0.0, 1.0, 200, dtype=np.float32)
Y = np.asarray(2 * np.exp(-3 * X) + 0.5, dtype=np.float32)
P0 = np.array([1.0, 1.0, 0.0], dtype=np.float32)
BOUNDS = (np.full(3, -10.0, np.float32), np.full(3, 10.0, np.float32))


def _recording_model(seen):
    def model(x, a, b, c):
        seen.update(str(v.dtype) for v in (x, a, b, c))
        return a * jnp.exp(-b * x) + c

    return model


MODEL = _recording_model(set())


def _tournament(model):
    selector = TournamentSelector(
        np.stack([P0, P0 * np.float32(1.1)]),
        GlobalOptimizationConfig(elimination_rounds=1, batches_per_round=2),
    )
    batches = ((X[i : i + 50], Y[i : i + 50]) for i in range(0, 200, 50))
    return selector.run_tournament(batches, model, top_m=1)[0]


FITS = {
    "curve_fit": lambda m: nlsq.curve_fit(m, X, Y, p0=P0, bounds=BOUNDS).popt,
    "CurveFit": lambda m: nlsq.CurveFit().curve_fit(m, X, Y, p0=P0).popt,
    "fit_auto_global": lambda m: (
        nlsq.fit(m, X, Y, p0=P0, bounds=BOUNDS, workflow="auto_global").popt
    ),
    "cmaes": lambda m: CMAESOptimizer().fit(m, X, Y, p0=P0, bounds=BOUNDS)["popt"],
    "multi_start": lambda m: (
        MultiStartOrchestrator().fit(m, X, Y, p0=P0, bounds=BOUNDS).popt
    ),
    "large_chunked": lambda m: nlsq.curve_fit_large(m, X, Y, p0=P0, strategy=Chunked())[
        0
    ],
    "large_exact": lambda m: nlsq.curve_fit_large(m, X, Y, p0=P0, strategy=Exact())[0],
    "exact_factory": lambda m: (
        exact_lm_fit(
            m,
            lambda n: ((X[i : i + n], Y[i : i + n]) for i in range(0, 200, n)),
            None,
            P0,
            chunk_size=100,
        ).x
    ),
    "least_squares": lambda m: (
        nlsq.LeastSquares().least_squares(m, P0, xdata=X, ydata=Y).x
    ),
    "large_dataset_fitter": lambda m: (
        nlsq.LargeDatasetFitter().fit(m, X, Y, p0=P0).popt
    ),
    # several chunks: the model is first called on a validation sample
    "large_dataset_multi_chunk": lambda m: (
        nlsq.LargeDatasetFitter(
            config=LDMemoryConfig(max_chunk_size=50, min_chunk_size=10)
        )
        .fit(m, X, Y, p0=P0)
        .popt
    ),
    "hybrid": lambda m: nlsq.AdaptiveHybridStreamingOptimizer().fit((X, Y), m, P0)["x"],
    "tournament": _tournament,
}


@pytest.fixture
def x64_off():
    jax.config.update("jax_enable_x64", False)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("name", FITS)
def test_narrow_float_input_is_computed_in_float64(name):
    seen: set[str] = set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        popt = FITS[name](_recording_model(seen))
    assert np.asarray(popt).dtype == np.float64
    assert seen == {"float64"}


@pytest.mark.parametrize("name", FITS)
def test_fit_switches_x64_back_on(name, x64_off):
    seen: set[str] = set()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        popt = FITS[name](_recording_model(seen))
    assert jax.config.jax_enable_x64
    assert any("switched it back on" in str(w.message) for w in caught)
    assert np.asarray(popt).dtype == np.float64
    assert seen == {"float64"}


SIGMA_FITS = {
    "curve_fit": lambda s: nlsq.curve_fit(MODEL, X, Y, p0=P0, sigma=s).popt,
    "cmaes": lambda s: CMAESOptimizer().fit(MODEL, X, Y, p0=P0, bounds=BOUNDS, sigma=s)[
        "popt"
    ],
    "large_exact": lambda s: nlsq.curve_fit_large(
        MODEL, X, Y, p0=P0, sigma=s, strategy=Exact()
    )[0],
}


@pytest.mark.parametrize("name", SIGMA_FITS)
def test_float32_sigma_is_widened_before_weighting(name):
    sigma = np.linspace(0.1, 0.3, 200, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        narrow = SIGMA_FITS[name](sigma)
        wide = SIGMA_FITS[name](sigma.astype(np.float64))
    assert np.asarray(narrow).dtype == np.float64
    # the two calls see identical float64 weights
    np.testing.assert_allclose(narrow, wide, rtol=1e-12)


def test_require_x64_is_silent_when_on():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        require_x64()


def test_to_float64_widens_only_narrow_floats():
    tree = (X, [np.arange(3), 1.5], {"z": jnp.ones(2, jnp.float16), "n": None})
    wide = to_float64(tree)
    assert wide[0].dtype == np.float64
    assert wide[1][0].dtype == tree[1][0].dtype and wide[1][1] == 1.5
    assert wide[2]["z"].dtype == np.float64 and wide[2]["n"] is None
    complex_values = np.ones(2, np.complex64)
    assert to_float64(complex_values) is complex_values


def test_result_prediction_bands_widen_narrow_predictors():
    seen: set[str] = set()
    result = nlsq.curve_fit(_recording_model(seen), X, Y, p0=P0)
    seen.clear()
    band = result.confidence_band(X)
    assert seen == {"float64"}
    assert all(np.asarray(v).dtype == np.float64 for v in band)


@pytest.mark.parametrize(
    "call",
    [
        lambda g, v: g.safe_exp(v),
        lambda g, v: g.safe_log(v),
        lambda g, v: g.safe_sqrt(v),
        lambda g, v: g.safe_divide(v, v + 1),
        lambda g, v: g.check_gradient(v),
        lambda g, v: g.check_and_fix_jacobian(v.reshape(100, 2))[0],
        lambda g, v: g.regularize_hessian(jnp.outer(v[:3], v[:3])),
    ],
)
def test_stability_guard_computes_in_float64(call):
    out = call(nlsq.NumericalStabilityGuard(), jnp.asarray(X))
    out = out[0] if isinstance(out, tuple) else out
    assert out.dtype == np.float64


def test_float32_round_off_is_not_read_as_signal():
    """Zero-spread tolerances keep the precision the input arrived in."""
    guard = nlsq.NumericalStabilityGuard()
    residuals = np.ones(100, np.float32)
    residuals[0] += np.spacing(np.float32(1))  # one unit in the last place
    assert not guard.check_residuals(jnp.asarray(residuals))[1]
    assert guard.check_residuals(jnp.asarray(residuals, jnp.float64))[1]


def test_local_jax_override_is_refused():
    """jax.enable_x64(False) wins over the global flag, so NLSQ must not compute."""
    with jax.enable_x64(False):
        for call in (
            lambda: nlsq.curve_fit(MODEL, X, Y, p0=P0),
            lambda: nlsq.config.enable_x64(True),
            require_x64,
        ):
            with pytest.raises(RuntimeError, match=r"jax\.enable_x64"):
                call()
    assert jax.config.jax_enable_x64


def _later_calls():
    """Public calls whose objects are built before x64 may be switched off."""
    unit = X[:2]
    seen: set[str] = set()
    result = nlsq.curve_fit(_recording_model(seen), X, Y, p0=P0)
    normalizer = ParameterNormalizer(P0, None)
    wrapper = NormalizedModelWrapper(MODEL, normalizer)
    loss = LossFunctionsJIT().get_loss_function("huber")
    custom = LossFunctionsJIT().get_loss_function(lambda z: jnp.stack([z, z, z]))
    zero, one = np.zeros(2, np.float32), np.ones(2, np.float32)

    def predictions():
        seen.clear()
        result.predictions  # noqa: B018 - evaluates the model
        assert seen == {"float64"}
        return result.residuals

    return {
        "predictions": predictions,
        "normalize": lambda: normalizer.normalize(P0),
        "denormalize": lambda: normalizer.denormalize(P0),
        "transform_bounds": lambda: normalizer.transform_bounds()[0],
        "wrapper": lambda: wrapper(X, *P0),
        "loss": lambda: loss(X, 1.0),
        "custom_loss": lambda: custom(X, 1.0),
        "builtin_model": lambda: nlsq.functions.exponential_decay(X, *P0),
        "to_bounds": lambda: go.transform_to_bounds(unit, zero, one),
        "from_bounds": lambda: go.transform_from_bounds(unit, zero, one),
        "latin_hypercube": lambda: go.latin_hypercube_sample(4, 2),
        "sobol": lambda: go.sobol_sample(4, 2),
        "halton": lambda: go.halton_sample(4, 2),
        "scale_samples": lambda: go.scale_samples_to_bounds(
            np.stack([unit, unit]), zero, one
        ),
        "center_samples": lambda: go.center_samples_around_p0(
            np.stack([unit, unit]), one, 0.5, zero, one
        ),
        "to_float64": lambda: to_float64(X),
    }


LATER = [
    "predictions",
    "normalize",
    "denormalize",
    "transform_bounds",
    "wrapper",
    "loss",
    "custom_loss",
    "builtin_model",
    "to_bounds",
    "from_bounds",
    "latin_hypercube",
    "sobol",
    "halton",
    "scale_samples",
    "center_samples",
    "to_float64",
]


@pytest.mark.parametrize("switched_off", [False, True])
@pytest.mark.parametrize("name", LATER)
def test_later_public_calls_stay_in_float64(name, switched_off):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        call = _later_calls()[name]
        if switched_off:
            jax.config.update("jax_enable_x64", False)
        try:
            assert call().dtype == np.float64
            assert jax.config.jax_enable_x64
        finally:
            jax.config.update("jax_enable_x64", True)


BUILTINS = {
    "linear": 2,
    "exponential_decay": 3,
    "exponential_growth": 3,
    "gaussian": 3,
    "lorentzian": 3,
    "sigmoid": 4,
    "power_law": 2,
}


@pytest.mark.parametrize("x_dtype", [np.int16, np.int32, np.uint8, np.float32])
@pytest.mark.parametrize("name", [*BUILTINS, "polynomial"])
def test_builtin_models_compute_narrow_parameters_in_float64(name, x_dtype):
    model = (
        nlsq.functions.polynomial(2)
        if name == "polynomial"
        else getattr(nlsq.functions, name)
    )
    narrow = np.linspace(0.3, 0.7, BUILTINS.get(name, 3), dtype=np.float32)
    x = np.arange(1, 6, dtype=x_dtype)
    for convert in (np.asarray, jnp.asarray):
        out = model(convert(x), *(convert(v) for v in narrow))
        assert out.dtype == np.float64
        np.testing.assert_allclose(
            out, model(x.astype(np.float64), *narrow.astype(np.float64)), rtol=1e-14
        )


def test_gaussian_with_a_tiny_float32_sigma_does_not_underflow():
    sigma = np.float32(1e-23)  # sigma**2 is zero in float32
    x = np.array([0.0, float(sigma)])
    out = nlsq.functions.gaussian(x, 1.0, 0.0, sigma)
    np.testing.assert_allclose(out, [1.0, np.exp(-0.5)], rtol=1e-14)


@pytest.mark.parametrize("switched_off", [False, True])
@pytest.mark.parametrize("name", ["huber", "soft_l1", "cauchy", "arctan"])
def test_public_rho_methods_compute_in_float64(name, switched_off):
    losses = LossFunctionsJIT()
    z = np.linspace(0.1, 3.0, 7, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if switched_off:
            jax.config.update("jax_enable_x64", False)
        try:
            rho = getattr(losses, name)(z, cost_only=False)
            assert jax.config.jax_enable_x64
        finally:
            jax.config.update("jax_enable_x64", True)
    assert rho.dtype == np.float64
    np.testing.assert_array_equal(
        rho, getattr(losses, name)(z.astype(np.float64), cost_only=False)
    )


@pytest.mark.parametrize("dtype", [np.int32, np.uint8, np.bool_])
@pytest.mark.parametrize("name", [*BUILTINS, "polynomial"])
def test_builtin_models_compute_integer_input_in_float64(name, dtype):
    model = (
        nlsq.functions.polynomial(2)
        if name == "polynomial"
        else getattr(nlsq.functions, name)
    )
    count = BUILTINS.get(name, 3)
    x = np.array([1, 0, 1], dtype=dtype)
    expected = model(x.astype(np.float64), *[1.0] * count)
    for params in ([1] * count, [dtype(1)] * count):
        for data in (x, jnp.asarray(x), x.tolist()):
            out = model(data, *params)
            assert out.dtype == np.float64
            np.testing.assert_allclose(out, expected, rtol=1e-14)


def test_exponential_growth_of_an_integer_grid_does_not_overflow_float32():
    out = nlsq.functions.exponential_growth(np.array([0, 90], np.int32), 1, 1, 0)
    np.testing.assert_allclose(out, [1.0, np.exp(90.0)], rtol=1e-14)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint8])
@pytest.mark.parametrize("name", ["huber", "soft_l1", "cauchy", "arctan"])
def test_public_rho_methods_compute_integer_input_in_float64(name, dtype):
    rho = getattr(LossFunctionsJIT(), name)
    z = np.array([0, 1, 200 if dtype is np.uint8 else 50_000], dtype=dtype)
    out = rho(z, cost_only=False)
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, rho(z.astype(np.float64), cost_only=False))


@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.bool_])
def test_svd_of_a_narrow_or_integer_matrix_is_computed_in_float64(dtype):
    J = np.array([[1, 1], [0, 1], [1, 0], [1, 1]], dtype=dtype)
    _, s, _ = compute_svd_with_fallback(J)
    assert s.dtype == np.float64
    np.testing.assert_array_equal(s, compute_svd_with_fallback(J.astype(np.float64))[1])


@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.bool_])
def test_sparse_products_of_narrow_or_integer_input_are_float64(dtype):
    J = np.array([[1, 1], [0, 1], [1, 0], [1, 1]], dtype=dtype)
    v = np.array([1, 1], dtype=dtype)
    f = np.array([1, 0, 1, 1], dtype=dtype)
    computer = SparseJacobianComputer()
    wide, v64 = J.astype(np.float64), v.astype(np.float64)
    product = computer.sparse_matrix_vector_product(csr_matrix(J), v)
    matvec, rhs = computer.sparse_normal_equations(csr_matrix(J), f)
    for got, expected in (
        (product, wide @ v64),
        (matvec(v), wide.T @ (wide @ v64)),
        (rhs, -wide.T @ f.astype(np.float64)),
    ):
        assert got.dtype == np.float64
        np.testing.assert_array_equal(got, expected)


def test_sparse_products_do_not_copy_float64_operands():
    J = csr_matrix(np.eye(3))
    v = np.ones(3)
    assert _real_to_float64(J) is J
    assert _real_to_float64(v) is v


@pytest.mark.parametrize("dtype", [np.int32, np.bool_, np.float32])
def test_cholesky_solver_accepts_integer_and_narrow_systems(dtype):
    A = np.array([[1, 0], [0, 1]], dtype=dtype)
    b = np.array([1, 0], dtype=dtype)
    solution = solve_with_cholesky_fallback(jnp.asarray(A), jnp.asarray(b))[0]
    assert solution.dtype == np.float64
    np.testing.assert_allclose(solution, [1.0, 0.0], rtol=1e-12)


def test_diagnostics_norms_of_float32_gradients_are_computed_in_float64():
    gradient = np.array([100000.0, 100003.0], dtype=np.float32)
    diagnostics = OptimizationDiagnostics()
    diagnostics.start_optimization(gradient.astype(np.float64))
    diagnostics.record_iteration(1, gradient, 1.0, gradient)
    monitor = ConvergenceMonitor()
    monitor.update(1.0, gradient, gradient)
    data = diagnostics.iteration_data[-1]
    assert data["gradient_norm"] == np.linalg.norm(gradient.astype(np.float64))
    assert data["parameters"].dtype == np.float64
    assert monitor.param_history[-1].dtype == np.float64


@pytest.mark.parametrize("dtype", [np.int32, np.float32])
def test_normalize_p0_bounds_returns_float64(dtype):
    p0 = normalize_p0_bounds(MODEL, np.ones(2, dtype), (-np.inf, np.inf))[0]
    assert p0.dtype == np.float64


@pytest.mark.parametrize(
    "dtype", [np.float16, jnp.bfloat16.dtype, np.float32, np.int32, np.bool_]
)
@pytest.mark.parametrize("name", [*BUILTINS, "polynomial"])
def test_builtin_estimate_p0_computes_in_float64(name, dtype):
    model = (
        nlsq.functions.polynomial(2)
        if name == "polynomial"
        else getattr(nlsq.functions, name)
    )
    x = (np.arange(1, 9) / 3).astype(dtype)
    y = np.array([2, 3, 5, 9, 12, 20, 31, 50]).astype(dtype) / 1
    y = y.astype(dtype)
    wide = (x.astype(np.float64), y.astype(np.float64))

    def outcome(data):
        try:
            return model.estimate_p0(*data)
        except ValueError as e:  # degenerate data is rejected the same way
            return str(e)

    assert outcome((x, y)) == outcome(wide)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_monitors_keep_cost_histories_in_float64(dtype):
    huge = np.finfo(dtype).max
    costs = [dtype(huge * f) for f in (0.9, 0.8, 0.7, 0.6, 0.5)]
    gradient = np.ones(2)
    monitor = ConvergenceMonitor()
    wide = ConvergenceMonitor()
    diagnostics = OptimizationDiagnostics()
    diagnostics.start_optimization(gradient)
    health = GradientMonitor(DiagnosticsConfig())
    for i, cost in enumerate(costs):
        monitor.update(cost, gradient, gradient, dtype(0.5))
        wide.update(float(cost), gradient, gradient, 0.5)
        diagnostics.record_iteration(i, gradient, cost, gradient, step_size=dtype(1))
        health.record_gradient(gradient, cost)
    assert monitor.detect_stagnation() == wide.detect_stagnation()
    assert diagnostics.convergence_monitor.detect_stagnation() == (
        wide.detect_stagnation()
    )
    for history in (
        monitor.cost_history,
        monitor.step_size_history,
        health._cost_history,
    ):
        assert all(np.asarray(v).dtype == np.float64 for v in history)


def test_quiet_diagnostics_do_not_widen_an_unused_jacobian(monkeypatch):
    jacobian = np.ones((8, 2), dtype=np.float32)
    widened = []

    def recording(tree, **kwargs):
        widened.extend(x for x in jax.tree_util.tree_leaves(tree) if x is jacobian)
        return to_float64(tree, **kwargs)

    monkeypatch.setattr("nlsq.utils.diagnostics.to_float64", recording)
    for verbosity, expected in ((0, 0), (1, 1)):
        diagnostics = OptimizationDiagnostics(verbosity=verbosity)
        diagnostics.start_optimization(np.ones(2))
        diagnostics.record_iteration(1, np.ones(2), 1.0, None, jacobian)
        assert len(widened) == expected


def test_float64_data_is_not_copied_before_estimation():
    x = np.arange(4.0)
    assert to_float64((x, x), integers=True)[0] is x
    assert _real_to_float64(x) is x
    narrow = np.arange(4, dtype=jnp.bfloat16.dtype)
    assert _real_to_float64(narrow).dtype == np.float64


@pytest.mark.parametrize("dtype", [jnp.bfloat16.dtype, np.float16, np.int32])
def test_estimate_initial_parameters_computes_in_float64(dtype):
    x = np.arange(1, 7).astype(dtype)
    y = (np.arange(1, 7) ** 2).astype(dtype)
    wide = (x.astype(np.float64), y.astype(np.float64))
    auto = estimate_initial_parameters(MODEL, x, y, "auto")
    assert auto.dtype == np.float64
    np.testing.assert_array_equal(
        auto, estimate_initial_parameters(MODEL, *wide, "auto")
    )
    given = estimate_initial_parameters(MODEL, x, y, x[:2])
    assert given.dtype == np.float64


@pytest.mark.parametrize("dtype", [np.uint32, np.uint64, np.int8])
def test_monitors_do_not_wrap_integer_values(dtype):
    costs = [3, 4, 3, 4, 4]

    def outcome(convert):
        gradient = convert(np.array([1, 1]))
        monitor = ConvergenceMonitor(window_size=5)
        diagnostics = OptimizationDiagnostics()
        diagnostics.start_optimization(np.ones(2))
        diagnostics.convergence_monitor.window_size = 5
        health = GradientMonitor(DiagnosticsConfig())
        for i, cost in enumerate(costs):
            monitor.update(convert(cost), gradient, gradient, convert(1))
            diagnostics.record_iteration(i, gradient, convert(cost), gradient)
            health.record_gradient(gradient, convert(cost))
        summary = diagnostics.get_summary_statistics()
        return (
            monitor.detect_oscillation(),
            diagnostics.convergence_monitor.detect_oscillation(),
            summary["cost_reduction"],
            list(health._cost_history),
        )

    assert outcome(lambda v: np.asarray(v, dtype)[()]) == outcome(
        lambda v: np.asarray(v, np.float64)[()]
    )


def test_gradient_maximum_at_the_int8_limit_is_positive():
    diagnostics = OptimizationDiagnostics()
    diagnostics.start_optimization(np.ones(1))
    diagnostics.record_iteration(1, np.ones(1), 1.0, np.array([-128], np.int8))
    assert diagnostics.iteration_data[-1]["gradient_max"] == 128.0
