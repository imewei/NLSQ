# Graph Report - NLSQ  (2026-11-27)

## Corpus Check
- 797 files · ~1,044,742 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 80 file(s) not represented in the graph (top: .ipynb 55, .csv 11, .npz 4)

## Summary
- 26712 nodes · 59136 edges · 753 communities (564 shown, 189 thin omitted)
- Extraction: 86% EXTRACTED · 14% INFERRED · 0% AMBIGUOUS · INFERRED: 8515 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `edfda783`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- .register
- DataLoader
- pathlib
- DiagnosticsConfig
- HybridStreamingConfig
- 04_gallery/chemistry/titration_curves.py
- jax_numpy
- CMAESConfig
- ExportPage
- safe_dumps
- IterationLogger
- IdentifiabilityReport
- IdentifiabilityAnalyzer
- validate_model
- ParameterSensitivityAnalyzer
- ThemeConfig
- test_wrapper_cache.py
- ._setup_normalization
- NLSQLogger
- curve_fit
- NumericalStabilityGuard
- ModelHealthIssue
- ._run_phase1_warmup
- ModelRegistry
- SessionState
- test_hybrid_config.py
- PerformanceProfiler
- MemoryBudgetSelector
- test_review_2026_11_15_stability_r1.py
- AdaptiveHybridStreamingOptimizer
- numpy
- test_review_fixes_2026_10_29.py
- CheckpointManager
- DangerousPatternVisitor
- AppState
- test_large_strategy_routing.py
- LDMemoryConfig
- UnifiedCache
- test_review_2026_11_04_streaming.py
- GlobalOptimizationConfig
- test_exact_lm.py
- FitVisualizer
- OptimizationRecovery
- test_core_d_review_2026_11_15.py
- LargeDatasetFitter
- test_checkpoint.py
- test_curvefit_golden_master.py
- TrustRegionReflective
- core/test_f1_round2_2026_11_18.py
- ParamConfigWidget
- FallbackOrchestrator
- exact_lm_fit
- minpack.py
- workflow.py
- ResultsPage
- test_review_2026_11_18_f8_gui_pages.py
- CurveFitResult
- test_r25_misc.py
- typing
- _record
- MemoryManager
- jax
- pytest
- AutosaveManager
- test_result.py
- json
- check_gpu_availability
- DataLoadingPage
- diagnostics/test_integration.py
- normal_equations.py
- adaptive_hybrid.py
- test_review_2026_11_18_r2_f7.py
- center_samples_around_p0
- ParameterNormalizer
- WarmupPhase
- MethodSelector
- GaussNewtonPhase
- run_fit
- LeastSquares
- test_f1_review_2026_11_18.py
- OptimizationDiagnostics
- test_review_2026_11_18_cli_f5.py
- fit
- curve_fit_large
- Auto
- common_scipy.py
- .least_squares
- test_review_2026_11_16_gui_r1.py
- test_enable_stability_does_not_cap_iterations_or_loosen_tolerances
- profile_optimization
- test_review_2026_11_16_streaming_hybrid_r1.py
- MemoryConfig
- ModelSelectionPage
- .fit
- linear
- test_trf_jit.py
- streaming/test_review_2026_11_18_r2_f4.py
- build_large_strategy
- tempfile
- OptimizeResult
- large_dataset.py
- MemoryEstimator
- test_review_2026_11_16_diagnostics_r1.py
- MultiStartOrchestrator
- test_core_c_review_2026_11_15.py
- problem.py
- guard.py
- test_init.py
- ._setup
- fit_adapter.py
- test_core_batch_a_review_2026_11_15.py
- .check_and_fix_jacobian
- solve_with_cholesky_fallback
- test_algorithm_efficiency.py
- run_batch
- test_review_2026_11_18r2_f8_gui_pages.py
- TestValidateCurveFitEdgeCases
- TestFallbackIntegration
- JAXConfig
- Chunked
- MatplotlibInlineTransformer
- compute_svd_with_fallback
- ChunkBufferPool
- exact_lm.py
- ConvergenceMonitor
- least_squares.py
- CurveFit
- linear
- os
- NotebookCell
- transform_to_bounds
- BIPOPRestarter
- TestNumericalStabilityGuardSafeMath
- PhaseOrchestrator
- trf.py
- test_review_2026_11_04_gui.py
- infer_bounds
- SafeSerializationError
- .allocate_array
- test_review_2026_11_18_utils_f6.py
- fun
- MemoryBudget
- model
- SparseOptimizer
- test_large_dataset.py
- test_normal_equations_characterization.py
- InputValidator
- .get_available_memory
- trf_jit.py
- estimate_p0_for_pattern
- TestValidateCurveFitInputs
- memory_manager.py
- validate_inputs
- test_host_device_transfers.py
- TestTRFBasic
- nlsq/gui_qt/__init__.py
- main
- estimate_initial_parameters
- ._problem
- TestBugFixRegressions
- AlgorithmSelector
- DefenseLayerTelemetry
- test_review_2026_11_15_stability_r1.py
- test_exact_lm_kernel_cache.py
- TestBIPOPExploreRange
- .analyze_problem
- JAX Patterns (tutorial)
- test_review_2026_11_16_utils_r1.py
- CLI Reference
- test_benchmark_core.py
- hybrid_config.py
- test_notebook_converters.py
- test_exact_lm_dispatch.py
- test_review_2026_11_26_b3_exact.py
- h5py
- large_fit.py
- recovery.py
- ProfileMetrics
- test_review_2026_11_26_b8_cli.py
- ._clip_update_norm
- Exact
- test_review_2026_11_18_round2_cli_f5.py
- test_cmaes_integration.py
- test_device_policy.py
- tests/conftest.py
- covariance.py
- Common Issues (troubleshooting)
- get_logger
- TestComprehensiveCoverage
- ClusterDetector
- TestJAXConfig
- exponential_decay
- test_problem.py
- test_large_fit_legacy_shim.py
- OptimizeWarning
- ProcessingTracker
- test_callbacks.py
- test_review_2026_11_26_b2_core.py
- test_review_2026_11_16_streaming_exact_r1.py
- gaussian
- .memory_guard
- test_review_2026_11_26_b4_hybrid.py
- TestCheckpointState
- ProfilerVisualization
- test_adaptive_hybrid_round2_fixes.py
- shutil
- test_memory_limit_wiring.py
- TestSecurityValidation
- test_hybrid_prepare_problem.py
- TestInitModule
- test_review_2026_11_18_r2_f3_hybrid.py
- test_common_jax.py
- functions.py
- test_adaptive_hybrid_integration.py
- warnings
- test_benchmark_cache.py
- nlsq.functions docs page (pre-built fit functions)
- fitting
- call_user_callback
- TestDangerousPatterns
- test_f2_review_2026_11_18.py
- test_covariance.py
- curve_fit() / fit() entry points
- test_review_2026_11_16_root_r2_codex.py
- test_pr63_review_followups.py
- _SafeASTValidator
- test_review_2026_11_04_core.py
- analyze_source_transfers
- TestTargetCoverage
- test_review_2026_11_26_b7_codex.py
- unified_cache.py
- ._validate_and_convert_arrays
- TestMaybeFlagInnerLoopLimit
- _capture_minpack_log
- integration/test_integration.py
- auto_global workflow (global optimization, bounds required)
- auto_select_algorithm
- TestNumericalEdgeCases
- phases/checkpoint.py
- GPUMemoryEstimator
- replace_plt_show
- TestAdditionalCoverage
- test_conditioning_helpers.py
- Adaptive Hybrid Streaming section
- test_trf_dataclasses.py
- test_review_2026_11_26_b6_stability.py
- TestConvergenceGuarantees
- test_svd_fallback_fast.py
- Materials Science Applications (how-to)
- Performance Optimization Guide
- run_notebooks.py
- LossFunctionsJIT
- CallbackChain
- test_review_2026_11_18_r2_f6_diagnostics.py
- ._setup_functions
- fallback.py
- CMAESDiagnostics
- cmaes_optimizer.py
- ._validate_bounds
- test_multistart_integration.py
- test_review_2026_11_16_root_r1.py
- ml_integration_tutorial.py
- nlsq.stability docs page
- curve_fit function (main user-facing API)
- nlsq.constants module docs
- result_enhancements_demo.py
- NullProfiler
- TRFConfig
- _hits_bound
- MatplotlibInlineTransformer
- test_r4_validation.py
- test_cmaes_review_2026_11_07.py
- TestEndToEndValidation
- re
- custom_algorithms_advanced.py
- regenerate_notebooks.py
- test_benchmark_memory.py
- test_main_paths.py
- TestValidatorsCoverage
- TestDefenseLayersCurveFitIntegration
- test_exact_lm_prototype.py
- test_review_2026_11_18_f3_hybrid.py
- test_profile_fit_paths.py
- Large Dataset Tutorial (handle_large_data)
- data
- .from_preset
- IPythonDisplayImportTransformer
- exponential_model
- TestCellUtilities
- test_exact_cov_accuracy.py
- ndarray
- sparse_parameter_selection_model
- TestRestoreStateValidation
- TestBenchmarkSuite
- fixture
- NLSQ API Reference (module toctree)
- CallbackBase
- ADR index and template
- fit_large_dataset
- main_plot
- callbacks_demo.py
- test_review_2026_11_11_callbacks_cmaes_p0.py
- PltShowReplacementTransformer
- test_core_review_2026_10_29.py
- test_global_review_2026_10_29.py
- ._run
- global_optimization/checkpoint.py
- TestValidatorIntegration
- nlsq.diagnostics.IssueCategory
- nlsq.large_dataset docs page
- test_adaptive_hybrid_active_set_perf.py
- custom_model_template.py
- _env_flag
- validate_multistart_config
- ._validate_sigma
- workflow_config_template.yaml
- TestMakeStrictlyFeasibleJax
- ProgressBar
- TRFProfiler
- .time_operation
- validate_group_variance_config
- SparseJacobianComputer
- test_review_2026_11_04c_chunked_fixes.py
- test_cg_solver.py
- test_review_2026_11_11_hybrid_round7.py
- Basic Data (tutorial)
- test_review_2026_11_18_f2_core.py
- TestSparseJacobianEdgeCases
- issue-tracker.md
- CMAESOptimizer
- NLSQ Performance Tuning Guide
- How Curve Fitting Works
- resource_limits
- PythonHighlighter
- test_residual_group_label_validation.py
- AllowlistVisitor
- test_trf_internal_helpers.py
- test_compare_adapters.py
- test_review_2026_11_26_b1_r2.py
- AdaptiveHybridStreamingOptimizer
- AdaptiveHybridStreamingOptimizer
- TestSparseJacobianNumericalEquivalence
- TestSelectorAnalysis
- precision/test_f1_round2_2026_11_18.py
- nlsq.streaming.large_fit docs page (Auto, InMemory, Chunked, Hybrid, Exact strategies; Multistart; fit_with_strategy)
- Custom Models (tutorial)
- NLSQ Notebook Introduction Templates (README)
- estimate_memory_requirements
- fitting
- visualization
- ._validate_finite_values
- quick_sitecustomize/sitecustomize.py
- core.py
- test_notebook_transformations.py
- Workflow System Overview
- test_r27_open_items.py
- 33 spec/runtime findings with failing-first regressions
- nlsq.workflow docs page
- NLSQ CLI Command Demonstrations (README)
- sigmoid
- .get_loss_function
- presets.py
- .visit_ImportFrom
- test_r5_fixes.py
- utils/validators.py
- test_review_2026_11_11_round5.py
- exponential_model
- test_notebook_integrity.py
- Trust Region Reflective Algorithm
- Concepts & Explanations (index)
- Desktop GUI Application (chapter index)
- matplotlib_pyplot
- custom_models.py
- test_svd_fallback_fast.py
- jacobian_mode_selector
- build_warmup_loss
- test_performance_regression.py
- sample_workflow.yaml
- _assert_single
- test_multistart_r7_fixes.py
- TestValidateCurveFitBasic
- tempfile
- test_group_variance_bounds.py
- validate_lr_schedule_config
- ._estimate_n_params
- TestConjugateGradientSolve
- TestRefactoringValidation
- TestAlgorithmSelector
- enhanced_error_messages_demo.py
- audit-synthesis-2026-11-04.md
- Docs release v0.8.0 (docs pass, redirects, benchmarks rewrite)
- 3-Workflow System (auto/auto_global/hpc)
- batch_fitting_many_datasets.py
- 09_gallery_advanced/physics/spectroscopy_peaks.py
- generate_sample_data.py
- confidence_band
- 01_basic_fit.yaml
- 03_custom_model.yaml
- main_plot
- visualization
- visualization
- visualization
- test_clear_during_compile_does_not_restore_old_entry
- polynomial
- ._check_annotation
- FallbackResult
- validate_range
- test_covariance_characterization.py
- diagnostics.py
- .record_event
- ._validate_data_shapes
- _gls_from_info
- exponential_model
- test_decomposition_performance.py
- _two_saves_then_damage
- streaming/test_review_2026_11_11_round7_sec.py
- test_compare_core.py
- 09 Advanced Gallery (Scripts README, fit() + workflow system)
- main_plot
- .temporary_allocation
- gpu_optimization_deep_dive.py
- nlsq/types.py
- .add_iteration
- data
- TestCondition1NormAccuracy
- test_dependency_layout.py
- TestAlgorithmSelectorBasic
- test_exact_1b_helpers.py
- NLSQ API Reference index
- 09_gallery_advanced/engineering/sensor_calibration.py
- main_plot
- residuals_plot
- main_plot
- residuals_plot
- main_plot
- residuals_plot
- data
- residuals_plot
- residuals_plot
- main_plot
- residuals_plot
- TestFunctionAttributes
- residuals_plot
- core/test_profiler.py
- ._estimate_conditioning
- analyze_bounds_quality
- ._validate_initial_guess
- TestPropertyBasedMemoryManager
- main_plot
- TestNumericalStabilityEdgeCases
- test_review_2026_11_04b_checkpoint.py
- TestLazyImportMechanism
- _ReleasingFileHandler
- large_param_model
- 09_gallery_advanced/biology/enzyme_kinetics.py
- TestPluginExceptionHandling
- .closeEvent
- TestSVDNoBounds
- unittest
- test_r26_misc.py
- test_hybrid_2d_x_routes.py
- PageState
- compute_svd_with_fallback
- NotebookTransformer (abstract base)
- compute_covariance
- visualization
- visualization
- visualization
- visualization
- visualization
- data
- visualization
- visualization
- .get_timing_data
- create_checkpoint_directory
- CLAUDE.md
- fitting
- TestJAXIntegration
- test_review_2026_11_11_cg_trust_region.py
- test_r10_cmaes_direct_nan_policy.py
- TestPendingThreadsDeferred
- test_rank_deficient_pcov_unchanged
- test_r2_validation.py
- configure_notebooks.py
- test_review_2026_11_26_b7_utils.py
- NLSQ Qt GUI Development Guide
- Kinetics Applications (how-to)
- 04_gallery/engineering/sensor_calibration.py
- data
- data
- residuals_plot
- 05_weighted_fit.yaml
- 07_2d_surface_fit.yaml
- data
- data
- data
- gaussian_peak.txt dataset (amplitude 10, mu 0.5, sigma 1.2)
- _column_norms
- _cutoff_last_pcov
- ._get_memory_usage
- _Scaled
- TestEdgeCases
- visualization
- TestTRFCoverage
- TestJITCompatibility
- TestNumericalEquivalence
- TestCheckIsfinite
- TestRecommendationsModule
- TestLinearFunction
- TestSnapshotForFit
- TestBenchmarkProblems
- TestDomainAgnosticDocumentation
- TestEdgeCases
- TestFloat64Precision
- TestValidateCurveFitMultidimensional
- Section 08 Workflow System (Scripts README)
- data
- 04_polynomial_fit.yaml
- 08_hdf5_data.yaml
- main_plot
- main_plot
- main_plot
- TestComputeGrad
- test_r3_hybrid_window.py
- data
- sample_workflow_visualization.yaml
- TestGradientCorrectness
- TestCalculateCost
- test_trf_select_step.py
- TestValidatorsExtended
- TestEdgeCases
- test_chunked_fit_fallback.py
- TestChunkConvergenceAccounting
- audit-spec-2026-11-04.md
- configure_notebooks.py CLI
- CMAESOptimizer
- Section 07 Global Optimization (Scripts README)
- TestModuleConstants
- test_trf_loss_function_cost_only_path
- NLSQ Scripts (maintenance utilities README)
- 02_builtin_models.yaml
- main_plot
- batch_workflow_1.yaml
- residuals_plot
- batch_workflow_2.yaml
- residuals_plot
- batch_workflow_3.yaml
- residuals_plot
- TestIssueCategory
- DiagnosticsReport
- TestMemoryConstraints
- check_core_install.py
- TestNoNaNInfInResults
- data
- test_review_2026_11_06_cli.py
- annotation
- TestLazyImportCategories
- exponential_csv_data
- TestEdgeCases
- TestDefaultLossFunc
- TestNumericalStability
- TestHealthStatus
- global_optimization/test_review_2026_11_11_round8.py
- _std_cov
- TestNoRandomizedSVD
- .test_scipy_compatibility_exponential_model
- TestInputValidator
- TestTestFileStructure
- _History
- audit-complexity-2026-11-04.md
- test_exact_prototype_bench.py
- histogram
- fitting
- nlsq.core.functions module
- nlsq.diagnostics module
- fitting
- include
- core/test_audit_standards_2026_11_04.py
- TestFunctionProperties
- TestBackwardCompatibility
- TestProfilerInterfaceCompatibility
- Repeated codebase review, 2026-11-05
- global_optimization/test_r4_config_validation.py
- test_hybrid_auto_layout.py
- Verification
- Streaming & Production Category Template
- data
- data
- sample_custom_model.py
- TestCLISubprocessInvocation
- simple_data
- _exact_pcov00
- TestExponentialDecay
- TestTRFProfilerInitialization
- test_review_2026_11_12_f10a_nstarts.py
- TestSparseJacobianCoverage
- TestComputeGradHat
- TestTrustRegionJITFunctionsInit
- TestDiagnosticLevel
- TestSVDBounds
- TestSolveTrSubproblemCG
- TestJITCompilation
- NLSQ Test Suite (tests README)
- TestIntegration
- TestEdgeCases
- TestConfigureNotebooksCli
- test_numerical_correctness.py
- TestAnalyticalSolutions
- TestGuardMath
- .test_optimization_determinism
- TestMultiFeatureXdataJacobian
- test_n2_dynamic_reads
- Stale global inspect.signature mock after inference moved to core/problem.py
- 09 Advanced Gallery (Notebooks README, fit() + presets)
- annotation
- data
- annotation
- histogram
- annotation
- data
- histogram
- annotation
- data
- histogram
- annotation
- data
- fitting
- histogram
- annotation
- histogram
- annotation
- histogram
- nlsq.device module
- test_r22_exact_scale.py
- test_initial_model_failure_does_not_replay_checked_data
- residuals_plot
- _make_style
- TestAtomicWrite
- sample_data
- test_save_iterations_fit.py
- nlsq.precision.bound_inference.infer_bounds
- test_review_2026_11_11_scale.py
- Gallery (Domain Examples) Category Template
- data
- data
- annotation
- data
- annotation
- data
- annotation
- data
- cost
- annotation
- default
- data
- TestVmapCompatibility
- test_review_factory_probe_20261105.py
- test_correlated_prediction_interval.py
- .test_least_squares_class
- test_custom_vjp_instances_do_not_share_a_bwd_rule
- test_result_jac_is_true_jacobian_for_rank_deficient_problem
- test_masked_sigma_rows.py
- TestSolveTrSubproblemCGBounds
- .test_least_squares_interface
- prepare_problem
- nlsq.error_messages module docs
- fit
- fit
- fitting
- fit
- fitting
- std_bands
- fit
- legend
- fit
- fit
- fitting
- fitting
- fitting
- fitting
- test_auto_global_forwards_sampler
- test_bind_ignores_concurrent_writes_to_shared_instance_state
- TestBannerScriptToNotebook
- Clipped
- notebook_sitecustomize/sitecustomize.py
- Advanced User Guide
- nlsq.callbacks.CallbackBase (autoclass page)
- JAX-specific utilities and functions
- nlsq.types API doc
- legend
- legend
- confidence_band
- confidence_band
- confidence_band
- model
- nlsq.diagnostics.run_plugins
- NumericalStabilityGuard (three modes)
- API token authentication (TEST_PYPI_API_TOKEN, PYPI_API_TOKEN)
- NLSQ Logo
- nlsq.callbacks module
- nlsq.caching module docs
- nlsq.logging API page
- GUI User Guide
- Docs build requirements
- precision/ (AlgorithmSelector, BoundsInference, ParameterNormalizer)

## God Nodes (most connected - your core abstractions)
1. `curve_fit()` - 891 edges
2. `HybridStreamingConfig` - 587 edges
3. `AdaptiveHybridStreamingOptimizer` - 448 edges
4. `DiagnosticsConfig` - 273 edges
5. `curve_fit_large()` - 254 edges
6. `CMAESConfig` - 215 edges
7. `LargeDatasetFitter` - 210 edges
8. `CurveFit` - 202 edges
9. `DataLoader` - 171 edges
10. `MemoryManager` - 168 edges

## Surprising Connections (you probably didn't know these)
- `Examples category 08: Workflow System (unified fit, tiers, HPC checkpointing)` --semantically_similar_to--> `3-Workflow System (auto/auto_global/hpc)`  [INFERRED] [semantically similar]
  examples/README.md → nlsq/cli/templates/workflow_config_template.yaml
- `Independent numerical patch review — 2026-11-04` --references--> `LeastSquares`  [INFERRED]
  docs/agents/audit-numerical-review-2026-11-04.md → nlsq/core/least_squares.py
- `Review rounds and final verification` --references--> `SessionState`  [INFERRED]
  docs/agents/audit-loop-2026-11-05.md → nlsq/gui_qt/session_state.py
- `NLSQ complexity audit — 2026-11-04` --references--> `TrustRegionJITFunctions`  [INFERRED]
  docs/agents/audit-complexity-2026-11-04.md → nlsq/core/trf_jit.py
- `NLSQ complexity audit — 2026-11-04` --references--> `CurveFitResult`  [INFERRED]
  docs/agents/audit-complexity-2026-11-04.md → nlsq/result/curve_fit_result.py

## Import Cycles
- 3-file cycle: `nlsq/core/__init__.py -> nlsq/core/trf.py -> nlsq/core/trf_jit.py -> nlsq/core/__init__.py`
- 4-file cycle: `nlsq/core/__init__.py -> nlsq/core/least_squares.py -> nlsq/core/trf.py -> nlsq/core/trf_jit.py -> nlsq/core/__init__.py`

## Hyperedges (group relationships)
- **Adaptive hybrid streaming four-phase pipeline** — docs_api_nlsq_adaptive_hybrid_streaming_phase0_normalization, docs_api_nlsq_adaptive_hybrid_streaming_phase1_lbfgs_warmup, docs_api_nlsq_adaptive_hybrid_streaming_phase2_streaming_gauss_newton, docs_api_nlsq_adaptive_hybrid_streaming_phase3_denormalization_covariance [EXTRACTED 1.00]
- **2026-11-04 parallel audit evidence reports** — docs_agents_audit_synthesis_2026_11_04, docs_agents_audit_standards_2026_11_04, docs_agents_audit_spec_2026_11_04, docs_agents_audit_support_2026_11_04, docs_agents_audit_cache_review_2026_11_04, docs_agents_audit_numerical_review_2026_11_04, docs_agents_audit_complexity_2026_11_04 [EXTRACTED 1.00]
- **nlsq.callbacks autodoc class pages** — docs_api_generated_nlsq_callbacks_callbackbase, docs_api_generated_nlsq_callbacks_callbackchain, docs_api_generated_nlsq_callbacks_earlystopping, docs_api_generated_nlsq_callbacks_iterationlogger [EXTRACTED 1.00]
- **Custom model security layers (denylist validator, strict allowlist, trusted bypass)** — docs_reference_cli_model_security_validator, docs_reference_cli_strict_allowlist_mode, docs_reference_cli_trusted_bypass [EXTRACTED 1.00]
- **Diagnostics analyzers aggregated into a health report** — docs_api_nlsq_diagnostics_identifiabilityanalyzer, docs_api_nlsq_diagnostics_gradientmonitor, docs_api_nlsq_diagnostics_parametersensitivityanalyzer, docs_api_nlsq_diagnostics_create_health_report, docs_api_nlsq_diagnostics_modelhealthreport [EXTRACTED 1.00]
- **Core fitting explanation guides (fitting, trust region, JAX autodiff)** — docs_explanation_how_fitting_works_doc, docs_explanation_trust_region_doc, docs_explanation_jax_autodiff_doc [EXTRACTED 1.00]
- **Fallback strategies implementing FallbackStrategy** — docs_api_nlsq_fallback_alternativemethodstrategy, docs_api_nlsq_fallback_perturbinitialguessstrategy, docs_api_nlsq_fallback_adjusttolerancesstrategy, docs_api_nlsq_fallback_addparameterboundsstrategy, docs_api_nlsq_fallback_userobustlossstrategy, docs_api_nlsq_fallback_rescaleproblemstrategy [EXTRACTED 1.00]
- **CMA-ES global optimization stack (optimizer, config, BIPOP, diagnostics)** — docs_reference_global_optimization_cmaes_optimizer, docs_reference_global_optimization_cmaes_config, docs_reference_global_optimization_bipop_restarter, docs_reference_global_optimization_cmaes_diagnostics [EXTRACTED 1.00]
- **Group variance regularization across config, warmup loss and Gauss-Newton phases** — docs_explanation_regularization_hybrid_streaming_config, docs_explanation_regularization_create_warmup_loss_fn, docs_explanation_regularization_gauss_newton_iteration, docs_explanation_regularization_group_variance_penalty [EXTRACTED 1.00]
- **GUI presets mapped onto the 3-workflow system** — docs_tutorials_routine_gui_desktop_presets_fast_preset, docs_tutorials_routine_gui_desktop_presets_robust_preset, docs_tutorials_routine_gui_desktop_presets_quality_preset [EXTRACTED 1.00]
- **4-layer defense strategy against warmup divergence** — docs_api_nlsq_hybrid_streaming_config_warm_start_detection, docs_api_nlsq_hybrid_streaming_config_adaptive_step_size, docs_api_nlsq_hybrid_streaming_config_cost_increase_guard, docs_api_nlsq_streaming_telemetry_layer4_step_clipping [EXTRACTED 1.00]
- **Hybrid streaming four-phase pipeline** — docs_developer_architecture_phase0_normalization, docs_developer_architecture_phase1_warmup, docs_developer_architecture_phase2_gauss_newton, docs_developer_architecture_phase3_finalization [EXTRACTED 1.00]
- **Large-dataset fitting APIs (curve_fit_large, LargeDatasetFitter, AdaptiveHybridStreamingOptimizer)** — docs_reference_large_data_curve_fit_large, docs_reference_large_data_large_dataset_fitter, docs_reference_large_data_adaptive_hybrid_streaming_optimizer [EXTRACTED 1.00]
- **Large-dataset engines selected by strategy spec** — docs_developer_architecture_curve_fit, docs_developer_architecture_exact_lm_fit, docs_developer_architecture_largedatasetfitter, docs_developer_architecture_adaptivehybridstreamingoptimizer [EXTRACTED 1.00]
- **curve_fit_large strategy types** — docs_api_nlsq_streaming_large_fit_auto, docs_api_nlsq_streaming_large_fit_inmemory, docs_api_nlsq_streaming_large_fit_chunked, docs_api_nlsq_streaming_large_fit_hybrid, docs_api_nlsq_streaming_large_fit_exact [EXTRACTED 1.00]
- **nlsq.caching.memory_manager autodoc pages** — docs_api_generated_nlsq_caching_memory_manager_memorymanager, docs_api_generated_nlsq_caching_memory_manager_clear_memory_pool, docs_api_generated_nlsq_caching_memory_manager_get_memory_manager, docs_api_generated_nlsq_caching_memory_manager_get_memory_stats [EXTRACTED 1.00]
- **Memory strategies chosen by memory budget analysis** — docs_tutorials_routine_three_workflows_index_standard_strategy, docs_tutorials_routine_three_workflows_index_chunked_strategy, docs_tutorials_routine_three_workflows_index_streaming_strategy [EXTRACTED 1.00]
- **NLSQ API level stack: fit, CurveFit, LeastSquares, TrustRegionReflective** — docs_tutorials_advanced_index_api_levels, docs_tutorials_advanced_core_apis_curve_fit_class_curvefit, docs_tutorials_advanced_core_apis_least_squares_leastsquares, docs_tutorials_advanced_core_apis_trf_optimizer_trf_algorithm [EXTRACTED 1.00]
- **Notebook category templates (Getting Started, Core, Gallery, Advanced, Feature Demos, Streaming)** — examples__templates_01_getting_started_template, examples__templates_02_core_tutorials_template, examples__templates_03_gallery_template, examples__templates_04_advanced_template, examples__templates_05_feature_demos_template, examples__templates_06_streaming_template [EXTRACTED 1.00]
- **Notebook transformers implementing NotebookTransformer strategy** — docs_developer_notebook_utilities_matplotlibinlinetransformer, docs_developer_notebook_utilities_ipythondisplayimporttransformer, docs_developer_notebook_utilities_pltshowreplacementtransformer, docs_developer_notebook_utilities_notebooktransformer [EXTRACTED 1.00]
- **Notebook transformers implementing NotebookTransformer** — docs_api_notebook_utils_matplotlibinlinetransformer, docs_api_notebook_utils_ipythondisplayimporttransformer, docs_api_notebook_utils_pltshowreplacementtransformer, docs_api_notebook_utils_notebooktransformer [EXTRACTED 1.00]
- **Streaming optimization phase workflow** — docs_api_nlsq_streaming_phases_warmupphase, docs_api_nlsq_streaming_phases_gaussnewtonphase, docs_api_nlsq_streaming_phases_phaseorchestrator, docs_api_nlsq_streaming_phases_checkpointmanager [EXTRACTED 1.00]
- **3-workflow system: auto, auto_global, hpc** — docs_tutorials_index_workflow_auto, docs_tutorials_index_workflow_auto_global, docs_tutorials_index_workflow_hpc [EXTRACTED 1.00]
- **The three NLSQ workflows (auto, auto_global, hpc)** — docs_tutorials_routine_three_workflows_auto_workflow_auto_workflow, docs_tutorials_routine_three_workflows_auto_global_workflow_auto_global_workflow, docs_tutorials_routine_three_workflows_hpc_workflow_hpc_workflow [EXTRACTED 1.00]
- **Bound inference API** — docs_api_generated_nlsq_precision_bound_inference_boundsinference_boundsinference, docs_api_generated_nlsq_precision_bound_inference_infer_bounds_infer_bounds, docs_api_generated_nlsq_precision_bound_inference_infer_bounds_for_multistart_infer_bounds_for_multistart, docs_api_generated_nlsq_precision_bound_inference_merge_bounds_merge_bounds, docs_api_generated_nlsq_precision_bound_inference_analyze_bounds_quality_analyze_bounds_quality [INFERRED 0.75]
- **ASCII/2D CLI datasets and test fixtures** — examples_scripts_10_cli_commands_data_gaussian_peak, examples_scripts_10_cli_commands_data_surface_2d, tests_cli_fixtures_sample_ascii, tests_cli_fixtures_sample_data_with_nan, tests_cli_fixtures_sample_surface_ascii [INFERRED 0.75]
- **NLSQ CLI integration-test workflow fixture suite (linear / visualization / 2D-surface)** — tests_cli_fixtures_sample_workflow, tests_cli_fixtures_sample_workflow_visualization, tests_cli_fixtures_workflow_2d_surface [INFERRED 0.75]
- **Model health reporting types** — docs_api_generated_nlsq_diagnostics_modelhealthreport_modelhealthreport, docs_api_generated_nlsq_diagnostics_modelhealthissue_modelhealthissue, docs_api_generated_nlsq_diagnostics_issueseverity_issueseverity, docs_api_generated_nlsq_diagnostics_issuecategory_issuecategory, docs_api_generated_nlsq_diagnostics_healthstatus_healthstatus [INFERRED 0.75]
- **Batch processing workflow set (nlsq batch)** — examples_scripts_10_cli_commands_workflows_batch_example_batch_workflow_1, examples_scripts_10_cli_commands_workflows_batch_example_batch_workflow_2, examples_scripts_10_cli_commands_workflows_batch_example_batch_workflow_3 [INFERRED 0.85]
- **Defense layer telemetry access API** — docs_api_generated_nlsq_streaming_adaptive_hybrid_defenselayertelemetry, docs_api_generated_nlsq_streaming_adaptive_hybrid_get_defense_telemetry, docs_api_generated_nlsq_streaming_adaptive_hybrid_reset_defense_telemetry [INFERRED 0.85]
- **Fallback retry strategies orchestrated by FallbackOrchestrator** — docs_api_generated_nlsq_stability_fallback_fallbackstrategy, docs_api_generated_nlsq_stability_fallback_adjusttolerancesstrategy, docs_api_generated_nlsq_stability_fallback_alternativemethodstrategy, docs_api_generated_nlsq_stability_fallback_perturbinitialguessstrategy, docs_api_generated_nlsq_stability_fallback_rescaleproblemstrategy, docs_api_generated_nlsq_stability_fallback_userobustlossstrategy, docs_api_generated_nlsq_stability_fallback_fallbackorchestrator [INFERRED 0.85]
- **fit() workflow documentation across sections 07, 08, 09 (notebooks and scripts)** — examples_notebooks_07_global_optimization_readme, examples_notebooks_08_workflow_system_readme, examples_notebooks_09_gallery_advanced_readme, examples_scripts_07_global_optimization_readme, examples_scripts_08_workflow_system_readme, examples_scripts_09_gallery_advanced_readme [INFERRED 0.85]
- **JAX-compatibility requirements for model functions (pure, jnp, JIT-safe)** — docs_tutorials_advanced_architecture_jax_patterns_pure_functions, docs_tutorials_advanced_architecture_jax_patterns_common_pitfalls, docs_tutorials_routine_getting_started_first_fit_model_function_rules, docs_tutorials_advanced_architecture_jax_patterns_jit_compilation [INFERRED 0.85]
- **Large dataset handling API (fitter, memory estimation, fit helper)** — docs_api_generated_nlsq_streaming_large_dataset_largedatasetfitter, docs_api_generated_nlsq_streaming_large_dataset_estimate_memory_requirements, docs_api_generated_nlsq_streaming_large_dataset_fit_large_dataset [INFERRED 0.85]

## Communities (753 total, 189 thin omitted)

### Community 0 - ".register"
Cohesion: 0.02
Nodes (61): _run_diagnostic_plugins(), DiagnosticPlugin, PluginRegistry, run_plugins(), PluginResult, clear_plugin_registry(), analyze(), ContextCapturingPlugin (+53 more)

### Community 1 - "DataLoader"
Cohesion: 0.01
Nodes (97): _check_aligned(), _check_load_size(), DataLoader, _cell(), _unquoted_rows(), _read(), _check(), _flatten_recording() (+89 more)

### Community 2 - "pathlib"
Cohesion: 0.02
Nodes (51): setup(), _write_removed_page_redirects(), _warn_output_collisions(), beside_workflow_file(), cfg_bool(), CLILogger, FitError, get_logger() (+43 more)

### Community 3 - "DiagnosticsConfig"
Cohesion: 0.02
Nodes (42): GradientMonitor, gradient_monitor_callback(), DiagnosticsConfig, TestNaNInfResiduals, TestCallbackIntegration, user_callback(), TestEdgeCases, TestExplodingGradientDetection (+34 more)

### Community 4 - "HybridStreamingConfig"
Cohesion: 0.01
Nodes (22): demo_adaptive_hybrid_streaming(), HybridStreamingConfig, test_public_streaming_can_disable_finite_check(), test_public_streaming_checks_finite_before_engine(), _guard(), test_cost_guard_fires_and_returns_best_params(), test_cost_guard_quiet_within_tolerance_and_on_first_iteration(), TestEdgeCases (+14 more)

### Community 5 - "04_gallery/chemistry/titration_curves.py"
Cohesion: 0.18
Nodes (6): _base_equivalents(), buffer_capacity(), diprotic_titration(), bisect(), monoprotic_titration(), simplified_titration()

### Community 6 - "jax_numpy"
Cohesion: 0.01
Nodes (92): logistic(), lorentzian(), lorentzian_jax(), two_peak_model(), logistic_growth(), trend_seasonal_model(), exp_no_offset(), exp_with_offset() (+84 more)

### Community 7 - "CMAESConfig"
Cohesion: 0.01
Nodes (64): CMA-ES inference regression disposition — 2026-11-05, CMAESConfig, CMAESOptimizer, test_cmaes_seed_none_leaves_global_rng_untouched(), test_cmaes_scalar_bounds_infer_positional_parameters_with_kwargs(), TestConfigValidation, TestDataStreaming, TestPopulationBatching (+56 more)

### Community 8 - "ExportPage"
Cohesion: 0.02
Nodes (55): ExportPage, TestFitResultInvalidation, test_failed_json_export_preserves_existing_file(), test_json_export_follows_existing_symlink(), test_large_bundle_script_loads_bundled_data(), _fitted_state(), test_export_falls_back_to_live_state_without_snapshot(), test_export_uses_settings_snapshot_not_live_state() (+47 more)

### Community 9 - "safe_dumps"
Cohesion: 0.02
Nodes (32): safe_dumps(), safe_loads(), test_complex_array_roundtrip(), test_dip_fit_keeps_negative_amplitude_with_default_bounds(), test_gaussian_and_lorentzian_p0_handle_dips(), test_safe_dumps_rejects_lossy_longdouble_dict_key(), test_safe_dumps_rejects_lossy_longdouble_scalar(), test_xdata_layout_error_names_expected_shape() (+24 more)

### Community 10 - "IterationLogger"
Cohesion: 0.10
Nodes (11): IterationLogger, test_curve_fit_with_callback_chain(), test_curve_fit_with_logger_callback(), test_iteration_logger_file(), test_iteration_logger_no_params(), test_iteration_logger_stdout(), test_iteration_logger_keeps_provided_file_after_close(), test_iteration_logger_closes_owned_file_when_footer_write_fails() (+3 more)

### Community 11 - "IdentifiabilityReport"
Cohesion: 0.02
Nodes (19): _collect_issues(), _compute_health_score(), _compute_total_time(), create_health_report(), GradientHealthReport, IdentifiabilityReport, TestNoCovarianceMatrix, TestCreateHealthReportFunction (+11 more)

### Community 12 - "IdentifiabilityAnalyzer"
Cohesion: 0.02
Nodes (19): _as_float64(), _column_log_scale(), _correlation_with_null_limit(), _directions_to_original(), _equilibrate_columns(), _fim_scale(), _host_eigh(), _host_svd() (+11 more)

### Community 13 - "validate_model"
Cohesion: 0.03
Nodes (36): AuditLogger, ModelValidationResult, validate_model(), test_attribute_by_string_hooks_are_rejected(), test_audit_logger_survives_unwritable_location(), test_global_level_applies_to_loggers_created_later(), test_plain_wraps_is_still_accepted(), TestDenylistBypassRegressions (+28 more)

### Community 14 - "ParameterSensitivityAnalyzer"
Cohesion: 0.02
Nodes (14): ParameterSensitivityAnalyzer, ParameterSensitivityReport, test_underdetermined_jacobian_matches_fim_analysis(), TestKnownSensitivityPatterns, TestMultiExponentialSensitivity, TestParameterSensitivityAnalyzer, TestParameterSensitivityAnalyzerEdgeCases, TestParameterSensitivityReport (+6 more)

### Community 15 - "ThemeConfig"
Cohesion: 0.02
Nodes (18): FitPlotWidget, _configure_pyqtgraph(), _downsample(), export_plot_image(), __getattr__(), _opengl_default(), LiveCostPlotWidget, StatusPainter (+10 more)

### Community 16 - "test_wrapper_cache.py"
Cohesion: 0.02
Nodes (92): clear_wrapper_cache(), _assert_cached_and_hits(), _assert_refused_and_matches_uncached(), _assert_state_change_misses(), _boltz(), _cacheable(), _cached_vs_uncached(), _Cfg (+84 more)

### Community 17 - "._setup_normalization"
Cohesion: 0.02
Nodes (10): TestAPIIntegrationCurveFit, TestLbfgsWarmupUtilities, TestLoopStrategyDispatch, TestNormalizedModelWrapper, TestPhase0NormalizationSetup, model(), TestPhase1LbfgsWarmup, TestPhaseTrackingInfrastructure (+2 more)

### Community 18 - "NLSQLogger"
Cohesion: 0.04
Nodes (13): _format_kwargs(), _format_range(), _get_operation_id(), NLSQLogger, TestNLSQLogger, test_interleaved_operations_do_not_leave_a_dead_id(), test_nested_operation_restores_parent_id(), test_save_iterations_flag_is_not_a_directory() (+5 more)

### Community 19 - "curve_fit"
Cohesion: 0.01
Nodes (45): curve_fit(), cov_spies(), _fit_recording(), _force_strategy(), model(), rank_deficient_model(), test_cmaes_with_refinement_does_not_log_twice(), test_cmaes_without_refinement_logs_covariance_skipped() (+37 more)

### Community 20 - "NumericalStabilityGuard"
Cohesion: 0.02
Nodes (30): NumericalStabilityGuard, _check_gradient_jit(), _check_jacobian_fast_jit(), _safe_divide_jit(), _safe_exp_jit(), _safe_log_jit(), _safe_norm_jit(), _safe_sqrt_jit() (+22 more)

### Community 21 - "ModelHealthIssue"
Cohesion: 0.03
Nodes (35): _determine_status(), _emit_warnings(), _sort_issues(), _normalize_issue(), _require_str(), get_recommendation(), Recommendations, AnalysisResult (+27 more)

### Community 22 - "._run_phase1_warmup"
Cohesion: 0.03
Nodes (19): _hybrid(), TestIterationCountRegression, TestColdStartScaffolding, TestLbfgsConvergence, gaussian_model(), good_initial_data(), linear_model(), near_optimal_data() (+11 more)

### Community 23 - "ModelRegistry"
Cohesion: 0.03
Nodes (36): ModelError, fit_param_range(), ModelRegistry, checked(), wrapper(), get_audit_logger(), parameter_names(), TestModelError (+28 more)

### Community 24 - "SessionState"
Cohesion: 0.03
Nodes (79): _bound_side(), _check_structure(), export_yaml_config(), import_cli_workflow(), load_yaml_config(), merge_configs(), _nfev(), _num() (+71 more)

### Community 25 - "test_hybrid_config.py"
Cohesion: 0.02
Nodes (17): exponential_decay(), main(), exponential_decay(), main(), TestAggressiveProfile, TestConservativeProfile, TestDefenseDisabledProfile, TestDefenseRelaxedProfile (+9 more)

### Community 26 - "PerformanceProfiler"
Cohesion: 0.05
Nodes (11): PerformanceProfiler, TestPerformanceProfiler, TestProfileContext, test_nested_profiles_keep_own_timing(), test_update_current_does_not_overwrite_methods(), test_w1_metadata_cannot_overwrite_exported_fields_or_inject_html(), test_w7_profile_state_is_per_thread(), test_p09_profile_context_reentrant() (+3 more)

### Community 27 - "MemoryBudgetSelector"
Cohesion: 0.04
Nodes (14): MemoryBudgetSelector, test_w8_bounded_layout_changes_the_strategy(), test_selector_not_standard_when_covariance_cannot_fit(), test_selector_validates_counts_with_a_supplied_budget(), test_constructor_safety_factor_beats_the_global_one(), test_global_safety_factor_changes_the_selected_strategy(), test_tiny_global_limit_changes_the_selected_strategy(), test_chunked_plan_limits_the_engine_chunk_size() (+6 more)

### Community 28 - "test_review_2026_11_15_stability_r1.py"
Cohesion: 0.03
Nodes (21): nlsq.stability.fallback.AdjustTolerancesStrategy (API page), nlsq.stability.fallback.AlternativeMethodStrategy (API page), nlsq.stability.fallback.FallbackStrategy (API page), nlsq.stability.fallback.PerturbInitialGuessStrategy (API page), nlsq.stability.fallback.RescaleProblemStrategy (API page), nlsq.stability.fallback.UseRobustLossStrategy (API page), AdjustTolerancesStrategy, AlternativeMethodStrategy (+13 more)

### Community 29 - "AdaptiveHybridStreamingOptimizer"
Cohesion: 0.02
Nodes (19): Authorized synthesis implementation, NLSQ complexity audit — 2026-11-04, AdaptiveHybridStreamingOptimizer, cg_body(), compute_jacobian_core(), test_scan_cost_uses_changed_data_with_same_fingerprint(), TestAbsentFeaturesFailLoudly, TestAccumulatePassMatchesSingleChunk (+11 more)

### Community 30 - "numpy"
Cohesion: 0.03
Nodes (101): autocorrelation(), offset_yield(), offset_yield(), reduced_chi2(), test_numeric_mask_has_same_covariance_as_boolean_mask(), linear_data(), _template(), test_exp_decay_rate_floor_scales_with_x_range() (+93 more)

### Community 31 - "test_review_fixes_2026_10_29.py"
Cohesion: 0.06
Nodes (15): _ensure_private_dir(), FitWorker, _decay_state(), _export_page(), _manager(), _mock_app_state(), test_n_points_zero_dim(), TestAbort (+7 more)

### Community 32 - "CheckpointManager"
Cohesion: 0.05
Nodes (10): CheckpointManager, CheckpointState, TestCheckpointManagerJaxConversion, TestCheckpointManagerLoad, TestCheckpointManagerSave, TestCheckpointManager, _state(), test_tournament_checkpoint_roundtrip() (+2 more)

### Community 34 - "AppState"
Cohesion: 0.02
Nodes (34): get_model(), AppState, MainWindow, FittingOptionsPage, app_state(), main_window(), test_set_model_clears_p0_and_bounds_only_when_model_changes(), test_advanced_restore_roundtrips_exactly() (+26 more)

### Community 35 - "test_large_strategy_routing.py"
Cohesion: 0.06
Nodes (109): Call, _call_multistart(), _CALLBACK(), _check_auto_chunked(), _check_auto_standard(), _check_auto_streaming(), _check_cf_auto_chunked(), _check_cf_auto_chunked_defaults() (+101 more)

### Community 36 - "LDMemoryConfig"
Cohesion: 0.03
Nodes (24): LDMemoryConfig, TestErrorRateLimiting, TestFailureDiagnostics, simple_model(), TestLoggerIntegration, TestMinSuccessRateThreshold, TestSaveDiagnosticsFlag, TestLargeDatasetMultiStart (+16 more)

### Community 37 - "UnifiedCache"
Cohesion: 0.03
Nodes (32): UnifiedCache, Scale, test_equal_callable_instances_keep_distinct_compilations(), test_disk_cache_enabled_warns(), test_static_arg_key_includes_type(), test_stats_expose_wrapper_time_alias(), test_decorator_end_to_end_kwarg_sweep(), test_kwarg_type_and_array_rank_still_distinguish() (+24 more)

### Community 38 - "test_review_2026_11_04_streaming.py"
Cohesion: 0.38
Nodes (9): _data(), _fitter(), _model(), test_chunked_check_finite_rejects_nan(), test_chunked_does_not_touch_global_numpy_rng(), test_chunked_dropped_chunks_warn(), test_hybrid_check_finite_rejects_nan(), test_hybrid_unpack_raises_on_failed_result() (+1 more)

### Community 39 - "GlobalOptimizationConfig"
Cohesion: 0.02
Nodes (78): GlobalOptimizationConfig, _NonIntegralValueError, _require_int(), _require_real(), _OutputShapeError, TournamentSelector, TestMultiStartWinnerWarning, model() (+70 more)

### Community 40 - "test_exact_lm.py"
Cohesion: 0.03
Nodes (101): box_certificate(), assert_kkt(), assert_close(), box_qp_max(), by_rate(), collinear_model(), data(), default_run() (+93 more)

### Community 41 - "FitVisualizer"
Cohesion: 0.03
Nodes (24): _generate_visualization(), cfg_get(), _broadcast_constant(), _field(), FitVisualizer, _lin(), test_cli_annotation_has_statistics(), spy() (+16 more)

### Community 42 - "OptimizationRecovery"
Cohesion: 0.02
Nodes (16): OptimizationRecovery, TestRecoveryCoverage, TestRecoveryExtended, TestOptimizationRecovery, test_numpy_false_success_flag_rejected(), TestRecoveryBasics, mock_optimization(), TestRecoveryBoundsHandling (+8 more)

### Community 43 - "test_core_d_review_2026_11_15.py"
Cohesion: 0.06
Nodes (43): _check_positive_int(), _check_threshold(), detect_jacobian_sparsity(), detect_sparsity_at_p0(), _is_points_last_2d(), _dense_jac(), _dev(), _linear() (+35 more)

### Community 44 - "LargeDatasetFitter"
Cohesion: 0.03
Nodes (35): Independent fix review — 2026-11-04, closure_serial(), discard(), LargeDatasetFitter, test_chunked_validation_accepts_slotted_callable(), TestLargeDatasetFitterFailurePcov, TestModelValidationCaching, model() (+27 more)

### Community 45 - "test_checkpoint.py"
Cohesion: 0.12
Nodes (25): CheckpointFingerprintMismatch, CMAESCheckpointState, HPCCheckpointManager, _sample_fingerprint(), _sample_state(), test_checkpoint_permissions_match_normal_file_creation(), test_checkpoint_state_construction(), test_failed_save_keeps_checkpoint_and_cleans_temporary_directory() (+17 more)

### Community 46 - "test_curvefit_golden_master.py"
Cohesion: 0.04
Nodes (15): exponential_model(), gaussian_model(), generate_exponential_data(), generate_gaussian_data(), generate_linear_data(), implementation_flag(), linear_model(), polynomial_model() (+7 more)

### Community 47 - "TrustRegionReflective"
Cohesion: 0.03
Nodes (23): _cg_inner_tol(), _gradient_status(), _read_attempt_scalars(), _timed_call(), TrustRegionReflective, fun(), jac(), test_convergence_criteria_reports_nonfinite_gradient() (+15 more)

### Community 48 - "core/test_f1_round2_2026_11_18.py"
Cohesion: 0.02
Nodes (59): BoundsTuple, _all_zero_weight_cases(), _boxed(), _LazySource, _lin(), _line(), _Spy, test_all_infinite_jax_sigma_is_rejected_on_cmaes_and_standard_routes() (+51 more)

### Community 49 - "ParamConfigWidget"
Cohesion: 0.10
Nodes (6): ParamConfigWidget, test_default_automatic_guess_remains_unbounded(), test_default_is_unbounded_and_typed_text_parses(), test_half_typed_text_is_normalised_on_focus_out(), test_tiny_and_large_values_round_trip_exactly(), test_a05_scalar_ndarray_bounds_are_repeated()

### Community 50 - "FallbackOrchestrator"
Cohesion: 0.04
Nodes (19): FallbackOrchestrator, exponential_decay(), linear(), TestFallbackIntegration, TestFallbackOrchestrator, TestFallbackOrchestratorRescaleDispatch, fake_curve_fit(), TestFallbackResultUnpacking (+11 more)

### Community 51 - "exact_lm_fit"
Cohesion: 0.04
Nodes (72): exact_lm_fit(), _assert_same(), big(), big_ref(), Boom, _centred(), _check_reads(), Counting (+64 more)

### Community 52 - "minpack.py"
Cohesion: 0.04
Nodes (59): NLSQ standards audit — 2026-11-04, Phantom fitted parameters from *args/**kwargs/keyword-only signature counting, prepare_bounds(), _apply_auto_bounds(), _apply_data_mask_points_last(), _apply_output_flags(), _apply_stability_checks(), _auto_bipop_budget() (+51 more)

### Community 53 - "workflow.py"
Cohesion: 0.05
Nodes (15): _check_count(), _check_safety_factor(), ClusterInfo, create_distributed_config(), get_multi_gpu_config(), _get_size_tier_index(), _get_tolerance_by_index(), MultiGPUConfig (+7 more)

### Community 54 - "ResultsPage"
Cohesion: 0.04
Nodes (39): _degeneracy_note(), _dense_grid(), _information_criteria(), ResultsPage, decimation_note(), _sorted_band(), test_export_figure_passes_sigma_and_statistics(), _poly_state() (+31 more)

### Community 55 - "test_review_2026_11_18_f8_gui_pages.py"
Cohesion: 0.04
Nodes (34): AdvancedOptionsWidget, _FloatEdit, test_tolerance_has_no_step_buttons(), test_tolerances_round_trip_and_clamp(), _run(), test_default_streaming_controls_add_no_note(), test_keyword_only_model_is_rejected(), test_layer_off_is_noted_on_result() (+26 more)

### Community 56 - "CurveFitResult"
Cohesion: 0.04
Nodes (20): analyze_fit_quality(), extract_confidence_intervals(), extract_fit_statistics(), call_model(), _check_alpha(), CurveFitResult, central(), pairs_of() (+12 more)

### Community 57 - "test_r25_misc.py"
Cohesion: 0.18
Nodes (15): _data(), _exp(), test_csv_comment_with_unbalanced_quote_keeps_data(), test_full_output_ier_reports_real_status(), test_ld_memory_config_lowered_max_only(), test_multistart_wrong_length_bounds_is_clear_error(), test_scipy_bounds_accepted_by_curve_fit_large_default(), test_scipy_bounds_accepted_on_every_path() (+7 more)

### Community 58 - "typing"
Cohesion: 0.04
Nodes (11): auto_configure_cmaes_memory(), cmaes_resident_bytes(), estimate_cmaes_memory_gb(), TestMemoryEstimation, test_chunk_guard_catches_parameter_dependent_batching(), TestAutoConfigureAccountsForResidentData, TestAutoConfigureCMAESMemory, TestCMAESConfigWithChunking (+3 more)

### Community 59 - "_record"
Cohesion: 0.21
Nodes (11): _assert_golden(), _assert_no_warnings(), _record(), test_exact_fully_degenerate_contract(), test_exact_golden(), test_exact_nonfinite_input_gives_inf_and_warns(), test_gls_golden(), test_hybrid_extreme_scales_stay_finite() (+3 more)

### Community 60 - "MemoryManager"
Cohesion: 0.04
Nodes (32): MemoryManager, predict(), TestAdaptiveSafetyFactor, TestChunkingStrategy, TestMemoryPrediction, test_peak_never_below_current(), _record_bounded(), _Slotted (+24 more)

### Community 61 - "jax"
Cohesion: 0.03
Nodes (49): exponential_decay(), count_failures(), final_cost(), gauss_newton(), step(), main(), make_datasets(), make_gn() (+41 more)

### Community 62 - "pytest"
Cohesion: 0.03
Nodes (55): ConfigError, check_filename_prefix(), validate_config_sections(), _restore_nlsq_cli_logger(), test_invalid_path_does_not_stop_other_workflows(), TestConfigError, _params(), test_bad_fitting_values_raise_config_error() (+47 more)

### Community 63 - "AutosaveManager"
Cohesion: 0.04
Nodes (57): AutosaveManager, _ExclusiveUnsupported, _file_identity(), _owned_by_live_session(), _read_snapshot(), _restore_model(), _restore_settings(), _restore_tombstone() (+49 more)

### Community 64 - "test_result.py"
Cohesion: 0.02
Nodes (43): _counting(), model(), simple_data(), simple_model(), model(), simple_result(), test_adjusted_r_squared(), test_aic() (+35 more)

### Community 65 - "json"
Cohesion: 0.02
Nodes (47): CLIError, _as_numpy(), _dumps(), NumpyJSONEncoder, ResultExporter, _sanitize_nonfinite(), _bound_array(), WorkflowRunner (+39 more)

### Community 66 - "check_gpu_availability"
Cohesion: 0.03
Nodes (21): check_gpu_availability(), check_plugin_conflicts(), _device_platform(), get_device_info(), get_gpu_info(), get_recommended_package(), get_system_cuda_version(), _is_gpu_device() (+13 more)

### Community 67 - "DataLoadingPage"
Cohesion: 0.03
Nodes (21): DataLoadingPage, ColumnSelectorWidget, TestAppStateDataChangedRefresh, TestRestore2DData, _fitting_page(), _no_modal_dialogs(), test_clear_button_clears_app_state(), test_csv_trailing_delimiter_drops_blank_column() (+13 more)

### Community 68 - "diagnostics/test_integration.py"
Cohesion: 0.03
Nodes (5): TestBackwardCompatibility, model(), TestDiagnosticsEdgeCases, TestDiagnosticsPerformance, TestDiagnosticsReportSummary

### Community 69 - "normal_equations.py"
Cohesion: 0.04
Nodes (46): evaluate(), _as64(), _block(), _block_finite(), closing_on_error(), _dot_contractions(), FactorySource, _fused_contractions() (+38 more)

### Community 70 - "adaptive_hybrid.py"
Cohesion: 0.05
Nodes (16): get_defense_telemetry(), exploration_data(), exponential_data(), exponential_decay_model(), near_optimal_data(), quadratic_data(), refinement_data(), reset_telemetry() (+8 more)

### Community 71 - "test_review_2026_11_18_r2_f7.py"
Cohesion: 0.04
Nodes (46): _clean_table_lines(), compute_statistics(), detect_columns(), detect_delimiter(), is_2d_mode(), load_from_clipboard(), load_from_file(), parse_numeric_rows() (+38 more)

### Community 72 - "center_samples_around_p0"
Cohesion: 0.03
Nodes (35): main(), multimodal_model(), compute_simple_discrepancy(), evaluate_starting_points(), main(), multimodal_model(), center_samples_around_p0(), get_sampler() (+27 more)

### Community 73 - "ParameterNormalizer"
Cohesion: 0.04
Nodes (24): NormalizedModelWrapper, ParameterNormalizer, test_c03_zero_p0_gets_positive_scale_without_x64(), test_normalizer_rejects_wrong_parameter_width(), TestBoundsStrategyRoundTripPrecision, TestNormalizedModelWrapper, model(), TestParameterNormalizer (+16 more)

### Community 74 - "WarmupPhase"
Cohesion: 0.03
Nodes (30): _is_transient_gn_error(), _reject_legacy_callback(), _chunked_loss(), _clip_update_norm(), coerce_residual_weights(), _create_lbfgs_optimizer(), _safe_norm(), WarmupPhase (+22 more)

### Community 75 - "MethodSelector"
Cohesion: 0.03
Nodes (19): exponential_model(), main(), exponential_model(), main(), diffusion_model(), main(), get_evosax_import_error(), is_evosax_available() (+11 more)

### Community 76 - "GaussNewtonPhase"
Cohesion: 0.03
Nodes (32): clip_to_radius(), GaussNewtonPhase, GNResult, project_gradient(), project_to_bounds(), reject_complex(), _relative_gradient(), scaled_norm() (+24 more)

### Community 77 - "run_fit"
Cohesion: 0.05
Nodes (24): run_fit(), _StdoutExporter, TestBatchMixedResults, TestEndToEndASCIIFit, TestEndToEndBatchProcessing, TestEndToEndCSVVisualization, TestErrorHandlingIntegration, TestYAMLConfigEdgeCases (+16 more)

### Community 78 - "LeastSquares"
Cohesion: 0.05
Nodes (54): CL_scaling_vector_jax(), LeastSquares, test_callers_pass_bounds_to_memory_estimate(), _jac(), _res(), _sres(), test_callback_exception_is_still_reported_not_fatal(), test_callback_gradient_norm_is_post_step() (+46 more)

### Community 79 - "test_f1_review_2026_11_18.py"
Cohesion: 0.03
Nodes (40): _is_accelerator_device(), _decay_data(), _exp(), test_absolute_sigma_covariance_does_not_overflow_intermediate(), test_all_false_data_mask_is_rejected(), test_auto_chunked_applies_data_mask(), test_auto_chunked_applies_sigma(), test_auto_chunked_resolves_p0_auto() (+32 more)

### Community 80 - "OptimizationDiagnostics"
Cohesion: 0.06
Nodes (15): OptimizationDiagnostics, test_start_optimization_clears_previous_convergence_history(), TestCheckConvergenceHealth, TestGenerateReport, TestOptimizationDiagnostics, _summary_for(), test_diagnostics_summary_exact_beyond_window(), test_diagnostics_summary_not_truncated_flag_false_for_short_runs() (+7 more)

### Community 81 - "test_review_2026_11_18_cli_f5.py"
Cohesion: 0.03
Nodes (44): _prepare_dest(), _publish_all(), run_config(), validate_path(), get_custom_model_template(), get_template_path(), get_workflow_template(), test_run_config_copies_both_templates() (+36 more)

### Community 82 - "fit"
Cohesion: 0.03
Nodes (19): fit(), _parse_goal_parameter(), calculate_adaptive_tolerances(), OptimizationGoal, test_adaptive_tolerances_string_goal_raises(), exponential_model(), test_polynomial_defaults_p0_inference(), polynomial_model() (+11 more)

### Community 83 - "curve_fit_large"
Cohesion: 0.03
Nodes (54): exponential_decay(), main(), curve_fit_large(), TestCurveFitLargeBasic, TestCurveFitLargeEdgeCases, TestCurveFitLargeMemory, data(), dispatch() (+46 more)

### Community 84 - "Auto"
Cohesion: 0.05
Nodes (49): Auto, _freeze_options(), Hybrid, InMemory, Multistart, _validate_chunk_size(), test_hybrid_config_verbose_is_honoured(), _model() (+41 more)

### Community 85 - "common_scipy.py"
Cohesion: 0.04
Nodes (20): check_termination(), evaluate_quadratic(), find_active_constraints(), intersect_trust_region(), make_strictly_feasible(), print_header_linear(), print_header_nonlinear(), print_iteration_linear() (+12 more)

### Community 86 - ".least_squares"
Cohesion: 0.05
Nodes (24): BaseMixin, BoundsMixin, BroydenTridiagonal, cubic_soft_l1(), ExponentialFittingProblem, fun_2d_trivial(), fun_bvp(), fun_rosenbrock() (+16 more)

### Community 87 - "test_review_2026_11_16_gui_r1.py"
Cohesion: 0.03
Nodes (57): _dedupe_notes(), _palette_for(), _theme_for_scheme(), ThemeManager, _exp3(), _FakeApp, _FakeHints, _FakePalette (+49 more)

### Community 89 - "profile_optimization"
Cohesion: 0.03
Nodes (14): PerformanceMetrics, profile_optimization(), TestIntegration, TestPerformanceImprovement, TestPerformanceMetrics, model(), TestAdaptiveMemoryReuse, model() (+6 more)

### Community 90 - "test_review_2026_11_16_streaming_hybrid_r1.py"
Cohesion: 0.05
Nodes (49): test_gauss_newton_step_ignores_near_zero_jacobian_column(), test_hybrid_handles_jacobian_columns_of_very_different_scale(), _cfg(), _chunk_loss_setup(), _exp_c(), _exp_model(), _fitter(), jax_value_and_grad() (+41 more)

### Community 91 - "MemoryConfig"
Cohesion: 0.04
Nodes (20): get_memory_config(), memory_context(), MemoryConfig, _full_batch_fits(), TestConfigCoverage, TestConfigEdgeCases, TestMemoryConfig, TestMemoryConfigFunctions (+12 more)

### Community 92 - "ModelSelectionPage"
Cohesion: 0.04
Nodes (16): get_latex_equation(), get_model_info(), get_polynomial_latex(), validate_jit_compatibility(), __getattr__(), ModelSelectionPage, CodeEditorWidget, test_recovered_data_only_session_applies_builtin_model() (+8 more)

### Community 93 - ".fit"
Cohesion: 0.03
Nodes (16): test_absolute_sigma_bad_rejected_by_direct_hybrid(), TestAdaptiveRetry, TestFaultToleranceCheckpoints, model(), TestFaultToleranceIntegration, TestNaNInfValidation, TestFitCallbackInvoked, TestLearningRateScheduleNotSilentlyIgnored (+8 more)

### Community 94 - "linear"
Cohesion: 0.03
Nodes (9): TestPrepareInputsArrayTypes, TestPrepareInputsBounds, linear(), model(), exponential(), TestPrepareInputsEdgeCases, TestPrepareInputsMethod, TestPrepareInputsP0 (+1 more)

### Community 95 - "test_trf_jit.py"
Cohesion: 0.21
Nodes (5): random_key(), scaling_diagonal(), simple_jacobian(), simple_residuals(), trf_funcs()

### Community 96 - "streaming/test_review_2026_11_18_r2_f4.py"
Cohesion: 0.05
Nodes (25): _call(), _kink(), _LazySource, _linear2(), _robust_data(), _sigma_dtype_cases(), _slope(), test_all_zero_weight_problem_is_rejected_at_the_fitter_boundary() (+17 more)

### Community 97 - "build_large_strategy"
Cohesion: 0.05
Nodes (35): ExactSolverError, build_large_strategy(), check_exact_sources(), _ChunkedStrategy, _ExactStrategy, _HybridStrategy, _InMemoryStrategy, Strategy (+27 more)

### Community 98 - "tempfile"
Cohesion: 0.03
Nodes (37): load_results(), main(), parameter_names(), parse_args(), print_table(), report_failures(), write_csv(), get_info_dict() (+29 more)

### Community 99 - "OptimizeResult"
Cohesion: 0.03
Nodes (7): OptimizeResult, TestOptimizeResultBasic, TestOptimizeResultComplex, TestOptimizeResultDir, TestOptimizeResultEdgeCases, TestOptimizeResultRepr, fitter_x_only()

### Community 100 - "large_dataset.py"
Cohesion: 0.04
Nodes (14): _ChunkFit, _ChunkNotConverged, _collect_if_rss_grew(), DatasetStats, _DefaultMinChunk, _normalize_inputs(), ProgressReporter, _rss_bytes() (+6 more)

### Community 101 - "MemoryEstimator"
Cohesion: 0.06
Nodes (8): estimate_memory_usage(), exponential_decay(), main(), exponential_decay(), main(), MemoryEstimator, TestCombinedMemoryEstimation, TestCPUMemoryDetection

### Community 102 - "test_review_2026_11_16_diagnostics_r1.py"
Cohesion: 0.03
Nodes (25): _validate_fim(), _clean_registry(), _corr_pair_jacobian(), _data(), _jac(), _model(), test_curve_fit_x64_off_tall_fit_is_not_rank_deficient(), test_longdouble_fim_tolerance_matches_float64_eigensolve() (+17 more)

### Community 103 - "MultiStartOrchestrator"
Cohesion: 0.02
Nodes (41): f_fit(), _context_aware_warnings(), _DeferStartWarnings, _eval_rows(), _fit_single_start(), _fit_start_quietly(), _format_tuple_mode(), f() (+33 more)

### Community 104 - "test_core_c_review_2026_11_15.py"
Cohesion: 0.06
Nodes (48): _clip_case(), _data(), _force_chunked(), sel(), _lin(), _lin1(), _lin_nan_data(), model() (+40 more)

### Community 105 - "problem.py"
Cohesion: 0.03
Nodes (51): _apply_padding_if_needed(), coerce_real_sigma(), _convert_and_validate_arrays(), _determine_parameter_count(), _finite_points(), _initialize_feasible(), _neutralize_unused_sigma(), _omit_nonfinite_rows() (+43 more)

### Community 106 - "guard.py"
Cohesion: 0.03
Nodes (13): apply_automatic_fixes(), check_problem_stability(), detect_collinearity(), detect_parameter_scale_mismatch(), estimate_condition_number(), _zero_mad_outliers(), TestApplyAutomaticFixes, TestCheckProblemStability (+5 more)

### Community 107 - "test_init.py"
Cohesion: 0.05
Nodes (4): TestCurveFitLargeAutoSizeDetection, linear(), TestCurveFitLargeOptionalParameters, TestCurveFitLargeSamplingRemoved

### Community 109 - "fit_adapter.py"
Cohesion: 0.04
Nodes (33): _CallbackWrapper, capture_fit_diagnostics(), create_fit_config_from_state(), evaluate_model(), execute_fit(), extract_convergence_info(), extract_parameter_uncertainties(), FitConfig (+25 more)

### Community 110 - "test_core_batch_a_review_2026_11_15.py"
Cohesion: 0.07
Nodes (51): pcov_from_jacobian(), _exact_reference(), _linear(), _nan_sigma(), _np_svd(), _omit_inputs(), _random_rank_deficient(), _rank2_of_3() (+43 more)

### Community 111 - ".check_and_fix_jacobian"
Cohesion: 0.04
Nodes (8): TestNumericalStabilityGuardEdgeCases, TestNumericalStabilityGuardJacobianCheck, TestFallbacksAreAnnounced, TestSvdFailureIsNotIllConditioning, _boom(), TestTallSkinnyConditionNumber, TestWideAndSquareConditionNumber, _well_conditioned()

### Community 112 - "solve_with_cholesky_fallback"
Cohesion: 0.05
Nodes (13): solve_with_cholesky_fallback(), eigenvalue_solve(), TestSolveWithCholeskyFallback, _head_cholesky_solve(), TestCholeskyEigenFallback, TestRound13, TestRound14, TestRound15 (+5 more)

### Community 113 - "test_algorithm_efficiency.py"
Cohesion: 0.04
Nodes (11): exponential_decay_large_scale(), exponential_decay_problem(), reset_telemetry_fixture(), simple_quadratic_problem(), model(), TestConvergenceEfficiency, TestEndToEndIntegration, TestFullFeatureSuite (+3 more)

### Community 114 - "run_batch"
Cohesion: 0.04
Nodes (44): BatchResults, _build_batch_summary(), _collect_batch_results(), _task(), _drain_futures(), _print_batch_summary(), run_batch(), _run_single_workflow() (+36 more)

### Community 115 - "test_review_2026_11_18r2_f8_gui_pages.py"
Cohesion: 0.03
Nodes (29): _histogram(), HistogramPlotWidget, population_std(), _unit_spread(), ResidualsPlotWidget, _make_widget_stub(), TestDegenerateRangeHistogram, TestGetStatisticsFiniteFiltering (+21 more)

### Community 117 - "TestFallbackIntegration"
Cohesion: 0.04
Nodes (11): damped_oscillation(), double_exponential(), exponential_decay(), gaussian(), hill_equation(), lorentzian(), power_law(), rational_function() (+3 more)

### Community 118 - "JAXConfig"
Cohesion: 0.07
Nodes (15): get_large_dataset_config(), JAXConfig, LargeDatasetConfig, test_large_config_setter_owns_its_input(), test_large_config_snapshot_owns_its_thresholds(), test_memory_config_setter_owns_its_input(), TestLargeDatasetConfig, TestMemoryContextManager (+7 more)

### Community 119 - "Chunked"
Cohesion: 0.05
Nodes (38): Chunked, _bounds_seen_by_fitter(), spy(), _data(), _model(), _Stop, test_balanced_chunks_with_sigma_stay_aligned(), test_chunk_bounds_are_computed_once_per_fit() (+30 more)

### Community 120 - "MatplotlibInlineTransformer"
Cohesion: 0.07
Nodes (3): TransformationPipeline, TestIntegration, TestTransformationPipeline

### Community 121 - "compute_svd_with_fallback"
Cohesion: 0.04
Nodes (9): compute_svd_with_fallback(), initialize_gpu_safely(), is_gpu_error(), _runtime_error_types(), TestSVDFallbackCoverage, TestSVDFallbackCoverage, TestComplexSVD, test_jax_runtime_error_is_gpu_error() (+1 more)

### Community 122 - "ChunkBufferPool"
Cohesion: 0.05
Nodes (24): comment_char, delimiter, dtype, skip_footer, skip_header, ascii, ChunkBufferPool, DataChunker (+16 more)

### Community 123 - "exact_lm.py"
Cohesion: 0.04
Nodes (40): check_bounds(), _check_factory_inputs(), _check_inputs(), check_model_contract(), f(), _damping(), _finite(), _free_device_bytes() (+32 more)

### Community 124 - "ConvergenceMonitor"
Cohesion: 0.08
Nodes (12): ConvergenceMonitor, test_divergence_detects_nan_costs(), TestDiagnosticsExtended, TestConvergenceMonitor, test_stagnation_is_scale_free(), test_plateau_then_drop_is_not_oscillation(), test_rejected_steps_with_monotone_progress_are_not_oscillation(), test_true_oscillation_still_detected() (+4 more)

### Community 125 - "least_squares.py"
Cohesion: 0.05
Nodes (29): _array_key(), _aval_key(), _canon_param(), _charge(), check_x_scale(), _config_key(), _from_jax(), _ImproperInputError (+21 more)

### Community 126 - "CurveFit"
Cohesion: 0.02
Nodes (48): cap_samples(), comprehensive_fitting_analysis(), create_diagnostic_data(), demonstrate_algorithm_selection(), demonstrate_memory_management(), format_limit(), ill_conditioned_model(), multi_peak_gaussian() (+40 more)

### Community 127 - "linear"
Cohesion: 0.06
Nodes (6): estimate_p0_linear(), linear(), TestLinearFunction, TestJITEquivalence, TestToleranceAssertions, linear_batch()

### Community 128 - "os"
Cohesion: 0.03
Nodes (39): half_life_from_lambda(), propagate_uncertainty(), _calculate_optimal_workers(), profile_transfers_runtime(), _build_env(), _get_output_log_path(), main(), _relative_to_scripts() (+31 more)

### Community 129 - "NotebookCell"
Cohesion: 0.07
Nodes (11): cell_contains_pattern(), create_ipython_display_import_cell(), create_matplotlib_config_cell(), find_cell_with_pattern(), find_first_code_cell_index(), has_ipython_display_import(), unique_cell_id(), uses_display() (+3 more)

### Community 130 - "transform_to_bounds"
Cohesion: 0.04
Nodes (27): _as_float(), compute_default_popsize(), transform_from_bounds(), transform_to_bounds(), TestComputeDefaultPopsize, TestNumericalStability, TestTransformFromBounds, TestTransformToBounds (+19 more)

### Community 131 - "BIPOPRestarter"
Cohesion: 0.04
Nodes (18): BIPOPRestarter, _save_checkpoint(), _run_end_reason(), test_bipop_fitness_history_tracks_global_best(), TestBIPOPRestarterBasic, TestBIPOPRestarterBestSolution, TestBIPOPRestarterBudget, TestBIPOPRestarterPopulationSizing (+10 more)

### Community 133 - "PhaseOrchestrator"
Cohesion: 0.06
Nodes (6): PhaseOrchestrator, TestPhaseEdgeCases, TestPhaseIntegrationWorkflow, TestPhaseOrchestratorRun, TestPhaseOrchestratorVerbosity, TestPhaseOrchestrator

### Community 134 - "trf.py"
Cohesion: 0.05
Nodes (30): check_termination_jax(), CommonJIT, _evaluate_quadratic1(), _evaluate_quadratic2(), _evaluate_quadratic_diagonal1(), _evaluate_quadratic_diagonal2(), in_bounds_jax(), intersect_trust_region_jax() (+22 more)

### Community 135 - "test_review_2026_11_04_gui.py"
Cohesion: 0.18
Nodes (10): _exp_state(), _results_page(), _spy_fit(), test_auto_global_without_bounds_is_reported_not_silent(), test_fit_adapter_forwards_global_settings(), test_results_page_handles_2d_surface_data(), test_results_page_model_failure_is_not_perfect_fit(), test_results_page_unexpected_error_shows_error_state() (+2 more)

### Community 136 - "infer_bounds"
Cohesion: 0.06
Nodes (7): BoundsInference, infer_bounds(), test_bound_inference_rejects_bad_safety_factor(), test_infer_bounds_rejects_non_finite_data(), TestBoundsInference, TestEdgeCases, TestInferBoundsFunction

### Community 137 - "SafeSerializationError"
Cohesion: 0.07
Nodes (29): _check_nested_structure(), _complex_to_serializable(), _convert_dict_to_serializable(), _convert_from_serializable(), _convert_to_serializable(), _deserialize_dict_key(), _deserialize_ndarray(), _float_to_serializable() (+21 more)

### Community 138 - ".allocate_array"
Cohesion: 0.06
Nodes (5): TestMemoryPooling, TestPoolKeyNormalization, test_pooled_array_is_not_handed_out_twice(), test_free_array_skips_readonly_and_strided_arrays(), TestLRUMemoryPool

### Community 139 - "test_review_2026_11_18_utils_f6.py"
Cohesion: 0.06
Nodes (6): _has_numeric_dtype(), test_bool_ydata_and_none_tol(), test_w9_least_squares_validator_rejects_dogbox(), test_p09_model_probe_rechecked_per_p0_and_sees_full_data(), test_slow_validation_scalar_p0_and_zero_d_probe_not_cached(), TestValidateLeastSquaresInputs

### Community 140 - "fun"
Cohesion: 0.04
Nodes (6): TestLossFunctions, fun(), TestMaxNfev, TestScalingOptions, TestToleranceCombinations, TestVerboseAndMonitoring

### Community 141 - "MemoryBudget"
Cohesion: 0.05
Nodes (20): MemoryBudget, test_budget_accepts_integral_float_and_numpy_int(), test_budget_rejects_bool_and_str(), test_budget_rejects_nonfinite_or_fractional(), test_chunked_size_accounts_for_fixed_allocations(), test_minimum_chunk_warns_when_fixed_blocks_leave_no_room(), test_peak_counts_three_jacobian_sized_buffers(), test_peak_includes_parameter_square_terms() (+12 more)

### Community 142 - "model"
Cohesion: 0.04
Nodes (5): TestBugFixRegressions, model(), TestCurveFitLarge, TestIntegrationLargeDatasets, TestLargeDatasetFitter

### Community 143 - "SparseOptimizer"
Cohesion: 0.06
Nodes (18): SparseOptimizer, test_flat_list_in_optimizer_sampling_and_chunks(), test_sparse_optimizer_list_xdata(), test_compute_sparse_jacobian_2d_ndarray_matches_list_form(), test_detect_sparsity_pattern_empty_sample(), test_optimize_with_sparsity_samples_points_axis(), test_should_use_sparse_force_for_huge_problem(), test_should_use_sparse_small_problem_false() (+10 more)

### Community 144 - "test_large_dataset.py"
Cohesion: 0.06
Nodes (26): _chunk_ssr_from_result(), _ssr_reuse_eligible(), _chunk_data(), _lin_model(), _run_chunked(), _run_gc_gate(), test_chunked_covariance_unchanged(), test_fit_chunked_reuses_result_cost() (+18 more)

### Community 145 - "test_normal_equations_characterization.py"
Cohesion: 0.08
Nodes (32): cached_kernel(), _assert_close(), _chunk_inputs(), _ckpt_config(), _config(), _dataset(), model(), _record_saves() (+24 more)

### Community 146 - "InputValidator"
Cohesion: 0.04
Nodes (25): InputValidator, test_estimate_n_params_without_p0_skips_defaults_and_kwargs(), test_m_equals_n_accepted_by_validator(), _lin(), test_degenerate_range_checks_skip_complex_data(), test_validator_accepts_bool_xdata(), test_validator_identical_x_is_warning_not_error(), test_validator_rejects_2d_p0_with_matching_len() (+17 more)

### Community 147 - ".get_available_memory"
Cohesion: 0.04
Nodes (10): TestCallFrequencyTracker, TestPsutilCallFrequency, TestTTLConfigurationComparison, TestAdaptiveMemoryTTL, TestMemoryAvailability, test_available_memory_refresh_bypasses_ttl_cache(), test_memory_availability_retry_sees_freed_memory(), test_adaptive_ttl_tiers() (+2 more)

### Community 148 - "trf_jit.py"
Cohesion: 0.07
Nodes (26): accept_step_scalars(), _calculate_cost(), _cg_core(), body_fn(), cond_fn(), _cg_trust_region_step(), boundary_step(), body_fn() (+18 more)

### Community 149 - "estimate_p0_for_pattern"
Cohesion: 0.05
Nodes (12): _as_float64(), detect_function_pattern(), estimate_p0_for_pattern(), _finite_points(), _sorted_by_x(), test_p0_exponential_decay_shifted_x(), TestDetectFunctionPattern, TestEstimateP0ForPattern (+4 more)

### Community 150 - "TestValidateCurveFitInputs"
Cohesion: 0.04
Nodes (6): test_validator_scalar_p0_still_ok(), test_w4_lm_still_requires_enough_points(), test_w4_underdetermined_trf_fit_is_not_an_error(), TestValidateCurveFitInputs, model(), TestValidateCurveFitParameters

### Community 151 - "memory_manager.py"
Cohesion: 0.07
Nodes (8): clear_memory_pool(), get_memory_manager(), get_memory_stats(), test_subrow_budget_reports_insufficient_memory(), TestGlobalFunctions, TestGlobalMemoryManagerIntegration, TestMemoryUsageReduction, TestMemoryManagerExtended

### Community 152 - "validate_inputs"
Cohesion: 0.04
Nodes (11): validate_inputs(), decorator(), test_r2_s5_validate_inputs_decorator_forwards_method(), test_c09_validate_inputs_forwards_args_kwargs_to_residual(), test_p09_decorator_applies_wrapped_defaults(), test_validate_inputs_binds_keywords_and_positional_options(), test_validate_inputs_keyword_only_defaults_and_varargs_forms(), linear() (+3 more)

### Community 153 - "test_host_device_transfers.py"
Cohesion: 0.08
Nodes (14): _acceptance_fixture(), _assert_outcome(), count_materializations(), getter(), np_wrapper(), _decay(), _outcome(), _run() (+6 more)

### Community 154 - "TestTRFBasic"
Cohesion: 0.05
Nodes (5): test_curve_fit_auto_solver_is_y_scale_invariant(), TestTRFBasic, model(), linear(), TestTRFSpecialCases

### Community 155 - "nlsq/gui_qt/__init__.py"
Cohesion: 0.06
Nodes (8): _exception_hook(), _package_version(), _parse_args(), run_desktop(), main(), test_run_desktop_signature_stays_compatible(), TestExceptionHook, TestImportGuards

### Community 156 - "main"
Cohesion: 0.13
Nodes (24): handle_config(), handle_gui(), handle_info(), main(), _cfg(), _csv(), _env(), test_config_output_creates_parent_dirs() (+16 more)

### Community 157 - "estimate_initial_parameters"
Cohesion: 0.05
Nodes (9): estimate_initial_parameters(), test_estimate_initial_parameters_ignores_nonfinite_points(), TestEdgeCases, TestEstimateInitialParameters, model(), TestIntegrationWithCurveFit, TestKeywordOnlyParams, TestUserEstimatorFailure (+1 more)

### Community 159 - "TestBugFixRegressions"
Cohesion: 0.02
Nodes (4): TestBugFixRegressions, make_jac(), TestMinpackCoverage, model()

### Community 160 - "AlgorithmSelector"
Cohesion: 0.03
Nodes (10): AlgorithmSelector, TestAlgorithmExplanation, TestAlgorithmSelection, TestPropertyBasedAlgorithmSelection, test_algorithm_analysis_ignores_model_variadics(), _analysis(), test_accuracy_preference_survives_noise_and_conditioning(), test_no_preference_still_relaxes_for_noise() (+2 more)

### Community 161 - "DefenseLayerTelemetry"
Cohesion: 0.07
Nodes (19): DefenseLayerTelemetry, _data(), _model(), test_fit_global_workflows_accept_multistart_and_lm(), test_fit_rejects_removed_preset_kwarg(), test_fit_with_workflow_forwards_multistart(), test_fit_workflow_show_progress_warns_not_raises(), test_telemetry_recent_events_nonpositive_n() (+11 more)

### Community 162 - "test_review_2026_11_15_stability_r1.py"
Cohesion: 0.04
Nodes (34): AddParameterBoundsStrategy, _fit_rescaled(), _fit_succeeded(), RescaleProblemStrategy, curve_fit(), TestAddParameterBoundsStrategy, TestRescaleProblemStrategy, scaled_linear() (+26 more)

### Community 163 - "test_exact_lm_kernel_cache.py"
Cohesion: 0.07
Nodes (31): _cached_stats(), _clean_cache(), _lookup(), inner(), _model(), _rule_model(), f(), test_budget_is_scoped_to_the_exact_cache() (+23 more)

### Community 165 - ".analyze_problem"
Cohesion: 0.04
Nodes (8): exponential(), linear(), TestDataAnalysis, TestEdgeCases, TestNPointsMultiDimX, TestProblemAnalysis, linear3(), f()

### Community 166 - "JAX Patterns (tutorial)"
Cohesion: 0.06
Nodes (43): JAX Patterns (tutorial), Automatic Differentiation (jax.grad / jacrev), Common JAX Pitfalls (traced shapes, in-place ops, Python control flow), JAX Device Placement (CPU/GPU), JIT Compilation (jax.jit to XLA), NLSQ Persistent JIT Cache (~/.cache/nlsq/jax_cache), vmap Batching, CurveFit Class (tutorial) (+35 more)

### Community 167 - "test_review_2026_11_16_utils_r1.py"
Cohesion: 0.03
Nodes (29): analyze_failure(), check_convergence_quality(), ConvergenceWarning, format_error_message(), OptimizationError, TestEnhancedErrorMessages, TestErrorMessageContent, e() (+21 more)

### Community 168 - "CLI Reference"
Cohesion: 0.07
Nodes (46): How-To Guides index, Migration Guide, compute_svd_adaptive replaced by compute_svd_with_fallback, CurveFitResult enhanced result object, Deprecation timeline, Removed domain workflow presets mapped to core presets, SloppyModelAnalyzer renamed ParameterSensitivityAnalyzer, v0.4.3 import path changes (nlsq.result) (+38 more)

### Community 169 - "test_benchmark_core.py"
Cohesion: 0.07
Nodes (15): BenchmarkMetrics, BenchmarkResults, double_exponential(), exponential_decay(), gaussian_peak(), generate_data(), get_memory_stats(), polynomial_5() (+7 more)

### Community 170 - "hybrid_config.py"
Cohesion: 0.02
Nodes (40): coerce_integral_fields(), ConfigValidationError, validate_cg_config(), validate_enum_value(), validate_error_handling_config(), validate_gauss_newton_config(), validate_gradient_clip(), validate_group_variance_bounds() (+32 more)

### Community 171 - "test_notebook_converters.py"
Cohesion: 0.07
Nodes (13): _assert_cells_compile(), _code(), _is_docstring(), _load_sitecustomize(), _regen(), test_max_samples_rejects_non_positive(), test_quick_flag_parsing(), test_quick_mode_caps_example_code_but_not_library_callers() (+5 more)

### Community 172 - "test_exact_lm_dispatch.py"
Cohesion: 0.08
Nodes (30): data(), exp_model(), _factory(), _full(), Lazy1D, spy(), test_bounded_dispatch_matches_module(), test_callable_xdata_with_ydata_raises() (+22 more)

### Community 173 - "test_review_2026_11_26_b3_exact.py"
Cohesion: 0.07
Nodes (39): _Blocks, constant(), _fitter(), line(), _line2(), _min_start(), _pairs(), test_auto_p0_ignores_rows_masked_in_strategy_options() (+31 more)

### Community 174 - "h5py"
Cohesion: 0.10
Nodes (16): reject_foreign_storage(), _fp(), saved(), _sparse(), _state(), _tamper_external_link(), _tamper_virtual(), test_cmaes_foreign_storage_is_rejected_before_other_checks() (+8 more)

### Community 175 - "large_fit.py"
Cohesion: 0.09
Nodes (22): reject_complex_inputs(), derive_chunk_size(), _all_finite(), _effective_exact(), _estimated_p0(), _exact_ineligible(), _fit_chunked(), _fit_exact() (+14 more)

### Community 176 - "recovery.py"
Cohesion: 0.11
Nodes (10): sample_in_bounds(), _methods(), test_bounded_trf_is_not_switched_to_lm(), test_never_proposes_dogbox(), test_unbounded_trf_to_lm_and_lm_to_trf(), test_finite_box_matches_linear_map(), test_half_infinite_and_unbounded_dims_stay_finite_and_in_bounds(), test_r2c_w2_open_interval_overflow_saturates_finite() (+2 more)

### Community 177 - "ProfileMetrics"
Cohesion: 0.05
Nodes (9): clear_profiling_data(), get_global_profiler(), ProfileContext, ProfileMetrics, TestGlobalProfiler, TestIntegration, TestProfileMetrics, test_r2_w2_end_profile_from_another_thread_stores_profile() (+1 more)

### Community 178 - "test_review_2026_11_26_b8_cli.py"
Cohesion: 0.05
Nodes (24): ColoredConsoleFormatter, Colors, JsonFormatter, TestColoredConsoleFormatter, TestStructuredLogging, _hdf5_config(), _line_workflow(), test_bare_visualization_keys_use_the_defaults() (+16 more)

### Community 179 - "._clip_update_norm"
Cohesion: 0.06
Nodes (3): TestLayer4StepClipping, TestPerformance, TestPropertyBased

### Community 180 - "Exact"
Cohesion: 0.09
Nodes (36): Exact, _assert_same(), _call(), _data(), model(), _spy_exact(), test_auto_dispatches_on_sample_count(), test_auto_is_not_resolved_when_sources_are_invalid() (+28 more)

### Community 181 - "test_review_2026_11_18_round2_cli_f5.py"
Cohesion: 0.06
Nodes (40): handle_batch(), _cwd_tmp(), _get_model(), _load_csv(), test_round2_bare_bool_histogram_is_disabled_not_a_crash(), test_round2_config_long_filename_is_a_handled_error(), test_round2_constant_model_scalar_prediction_is_plotted(), test_round2_dataclass_with_postponed_annotations_loads() (+32 more)

### Community 182 - "test_cmaes_integration.py"
Cohesion: 0.05
Nodes (7): TestAutoGlobalCMAESKwargsLeak, TestCMAESConfigPassthrough, TestCMAESDiagnosticsIntegration, TestCMAESLogging, TestCMAESOptimizerIntegration, model(), TestEvosaxUnavailabilityFallback

### Community 183 - "test_device_policy.py"
Cohesion: 0.06
Nodes (32): _cpu_platform_available(), host_device(), use_host_for_small_svd(), use_host_svd_for(), _covariance_svd(), _svd_no_bounds(), test_use_host_svd_for_inspects_array_platform_not_default_backend(), test_use_host_svd_for_uses_array_platform() (+24 more)

### Community 184 - "tests/conftest.py"
Cohesion: 0.05
Nodes (20): cleanup_jax_memory(), compiled_models(), configure_jax_for_tests(), exponential_data(), exponential_func(), linear_data(), generate(), linear_func() (+12 more)

### Community 185 - "covariance.py"
Cohesion: 0.07
Nodes (20): _column_norms_host(), _exact_multiple(), _min_norm_factor(), normal_condition(), _numpy_svd(), pcov_from_normal(), _power_of_two_scale(), _rank_deficient_factors() (+12 more)

### Community 186 - "Common Issues (troubleshooting)"
Cohesion: 0.07
Nodes (39): GPU Setup (tutorial), NVIDIA CUDA JAX install (cuda12-local / cuda13-local), CUDA_VISIBLE_DEVICES GPU selection, nlsq.device.get_device_info, NLSQ_FORCE_CPU / JAX_PLATFORM_NAME=cpu env vars, AMD ROCm JAX install, XLA_PYTHON_CLIENT_PREALLOCATE / MEM_FRACTION GPU memory env vars, GPU Usage (tutorial) (+31 more)

### Community 187 - "get_logger"
Cohesion: 0.03
Nodes (29): enable_debug_mode(), enable_performance_tracking(), enable_verbose_mode(), get_logger(), LogLevel, set_global_level(), _StderrUnlessRootConfigured, _safe_filename() (+21 more)

### Community 189 - "ClusterDetector"
Cohesion: 0.07
Nodes (11): create_checkpoint_directory(), load_latest_checkpoint(), main(), optimization_with_checkpoints(), save_checkpoint(), ClusterDetector, test_gpu_count_uses_local_devices(), test_pbs_blank_only_nodefile_is_none() (+3 more)

### Community 190 - "TestJAXConfig"
Cohesion: 0.06
Nodes (7): enable_x64(), is_x64_enabled(), precision_context(), test_x64_controls_follow_live_jax_flag(), TestJAXConfig, worker(), TestJAXConfigIntegration

### Community 191 - "exponential_decay"
Cohesion: 0.08
Nodes (4): estimate_p0_exponential_decay(), exponential_decay(), TestExponentialDecay, exp_decay_single()

### Community 192 - "test_problem.py"
Cohesion: 0.05
Nodes (19): _data(), _decay_data(), _exp_decay(), _lin(), _model(), _prepare(), TestAutoBoundsAndMisc, TestCurveFitApiRegressions (+11 more)

### Community 193 - "test_large_fit_legacy_shim.py"
Cohesion: 0.10
Nodes (32): _check_exact_legacy_options(), __getattr__(), _legacy_to_strategy(), _same_value(), test_legacy_options_reach_the_default_exact(), _data(), model(), test_every_curve_fit_method_translates() (+24 more)

### Community 194 - "OptimizeWarning"
Cohesion: 0.05
Nodes (17): _check_unknown_options(), OptimizeWarning, TestCheckUnknownOptions, TestOptimizeWarning, test_callback_chain_wrapped_varargs_child(), w(), wrapped(), _fitter() (+9 more)

### Community 196 - "test_callbacks.py"
Cohesion: 0.06
Nodes (17): EarlyStopping, StopOptimization, test_callback_base(), __call__(), test_callback_stop_reports_status_minus_two(), stop_at_two(), test_curve_fit_callback_error_handling(), test_curve_fit_callback_none() (+9 more)

### Community 197 - "test_review_2026_11_26_b2_core.py"
Cohesion: 0.08
Nodes (28): _custom_rho(), _line(), _narrow_rho(), _piecewise_fit(), test_array_like_transform_fits(), test_auto_detected_sparsity_reports_the_dense_solver(), test_bounded_cg_never_builds_a_square_diagonal(), observe() (+20 more)

### Community 198 - "test_review_2026_11_16_streaming_exact_r1.py"
Cohesion: 0.08
Nodes (31): _exp(), _exp_data(), test_a_large_observation_does_not_hide_a_wrong_small_one(), test_bounded_fit_with_a_held_variable_matches_trf(), test_chunked_route_uses_the_global_memory_limit(), spy(), test_data_scale_overflow_does_not_declare_convergence(), test_default_tolerance_popt_matches_the_tight_optimum() (+23 more)

### Community 199 - "gaussian"
Cohesion: 0.10
Nodes (5): gaussian(), test_reexported_builtin_is_not_given_helpers(), TestExponentialGrowth, TestGaussian, TestIntegrationWithCurveFit

### Community 200 - ".memory_guard"
Cohesion: 0.04
Nodes (8): TestMemoryGuard, TestMemoryManagerBasic, TestMemoryStats, _Holder, test_identity_tag_distinguishes_methods_of_same_instance(), test_memory_guard_measures_real_delta_within_ttl(), test_unified_cache_rejects_nonpositive_maxsize(), test_get_memory_stats_survives_concurrent_allocations()

### Community 201 - "test_review_2026_11_26_b4_hybrid.py"
Cohesion: 0.06
Nodes (62): data_batch_generator(), scan_cost(), chunk_ssr(), scan_body(), base_sums(), loss_fn(), penalty(), _chunk_local_loss() (+54 more)

### Community 203 - "ProfilerVisualization"
Cohesion: 0.03
Nodes (14): _finite_json(), _json_default(), ProfilerVisualization, ProfilingDashboard, TestEdgeCases, TestIntegration, TestProfilerVisualization, TestProfilingDashboard (+6 more)

### Community 204 - "test_adaptive_hybrid_round2_fixes.py"
Cohesion: 0.07
Nodes (11): _exp_model(), _fast_config(), _step_model(), TestCallbackReceivesPhysicalParams, TestGroupVariancePhysicalUnits, TestHybridAbsoluteSigma, TestMaxIterationsWarning, TestMaxIterationsWarningAttribution (+3 more)

### Community 205 - "shutil"
Cohesion: 0.08
Nodes (13): _model(), test_failing_bounds_is_an_error_not_unconstrained(), test_failing_estimate_p0_warns_and_falls_back(), test_validator_rejects_exec_and_spawn_primitives(), _result(), test_legit_code_still_validates(), test_round8_payloads_rejected(), test_shipped_models_still_validate() (+5 more)

### Community 206 - "test_memory_limit_wiring.py"
Cohesion: 0.10
Nodes (33): set_memory_limits(), _available(), _restore_global_memory_config(), _swap_between_reads(), test_chunked_config_does_not_discount_the_global_safety_factor_twice(), test_chunked_route_sees_the_users_global_limit_and_restores_it(), spy(), test_config_that_leaves_the_limit_unset_does_not_pin_the_default() (+25 more)

### Community 208 - "test_hybrid_prepare_problem.py"
Cohesion: 0.08
Nodes (23): finite_rows(), _data(), _model(), _model_2d(), _points_first_ctx(), reached(), _Reached, _run() (+15 more)

### Community 210 - "test_review_2026_11_18_r2_f3_hybrid.py"
Cohesion: 0.12
Nodes (28): _cfg(), _fit(), _lin(), _phase_cfg(), test_all_rejected_run_reports_cost_at_retained_start(), test_batch_dependent_model_is_differentiated_as_evaluated(), f(), test_column_response_is_flattened_not_broadcast() (+20 more)

### Community 212 - "functions.py"
Cohesion: 0.09
Nodes (7): _amplitude_at_origin(), bounds_exponential_decay(), bounds_linear(), estimate_p0_exponential_growth(), exponential_growth(), TestExponentialGrowth, test_c03_growth_p0_converges_with_baseline_on_shifted_x()

### Community 213 - "test_adaptive_hybrid_integration.py"
Cohesion: 0.09
Nodes (5): TestCheckpointResume, TestCovarianceAccuracy, TestFullPipelineIntegration, exponential_model(), TestLargeDatasetPerformance

### Community 214 - "warnings"
Cohesion: 0.03
Nodes (56): _raise_removed_preset_error(), fit(), k(), data(), _linear(), test_goal_injected_tolerances_do_not_warn(), test_linear_loss_is_accepted(), test_other_ignored_options_warn_once() (+48 more)

### Community 215 - "test_benchmark_cache.py"
Cohesion: 0.08
Nodes (6): Fresh verification after interrupted broad run — 2026-11-05, create_psutil_mock(), TestLRUEvictionPatterns, TestLRUMemoryPoolBenchmark, TestMemoryPoolEfficiency, TestPoolBenchmarkSuite

### Community 216 - "nlsq.functions docs page (pre-built fit functions)"
Cohesion: 0.06
Nodes (37): nlsq.algorithm_selector module docs, AlgorithmSelector, auto_select_algorithm, Dogleg, Levenberg-Marquardt (LM), Selection criteria (size, bounds, conditioning, nonlinearity, sparsity), nlsq.bound_inference module docs, analyze_bounds_quality (+29 more)

### Community 217 - "fitting"
Cohesion: 0.05
Nodes (36): lower, upper, sigma, x, y, delimiter, header, skip_header (+28 more)

### Community 218 - "call_user_callback"
Cohesion: 0.08
Nodes (25): call_user_callback(), _saves_iteration_history(), wrapper(), _save_iterations_setting(), test_callback_with_positional_only_and_keyword_only_arguments(), test_gpu_memory_estimate_is_per_device_not_summed(), dev(), cb() (+17 more)

### Community 220 - "test_f2_review_2026_11_18.py"
Cohesion: 0.08
Nodes (20): minimize_quadratic_1d(), reflective_transformation(), _ls(), test_data_mask_is_validated_against_observations(), test_detect_sparsity_prefers_residual_count_axis_match(), test_diagnostics_receive_the_optimizers_actual_counters(), test_direct_residual_masked_nan_row_does_not_poison_reverse_mode(), test_direct_residual_rejects_transform() (+12 more)

### Community 221 - "test_covariance.py"
Cohesion: 0.08
Nodes (38): _assert_accurate(), _gauss(), _H_pcov(), _J_pcov(), _jac(), _pcov_of(), _rank_and_pcov(), _RecordingLogger (+30 more)

### Community 222 - "curve_fit() / fit() entry points"
Cohesion: 0.05
Nodes (43): Performance and Profiling section, nlsq.unified_cache API doc, Shape-relaxed cache keys (func_hash, dtype, rank), UnifiedCache, Data quality checks (duplicates, outliers, degenerate data), Validator fast mode, InputValidator, InputValidator.validate_curve_fit_inputs (+35 more)

### Community 223 - "test_review_2026_11_16_root_r2_codex.py"
Cohesion: 0.08
Nodes (33): _safe_norm(), solve_lsq_trust_region_jax(), solve_lsq_trust_region(), phi_and_derivative(), norm(), test_solve_lsq_trust_region_full_rank_returns_gn_step(), test_solve_lsq_trust_region_iterative_path(), test_secular_solvers_scale_invariant() (+25 more)

### Community 224 - "test_pr63_review_followups.py"
Cohesion: 0.04
Nodes (53): check_tolerance(), _check_optimizer_kwargs(), check_not_nan(), check_sigma_values(), coerce_absolute_sigma(), is_integral(), is_integral_count(), require_usable_tolerances() (+45 more)

### Community 225 - "_SafeASTValidator"
Cohesion: 0.05
Nodes (10): load_custom_model_file(), parse_custom_model_string(), _SafeASTValidator, SecurityError, _env_dump_items(), TestS1StrictModels, TestS7EnvDump, test_custom_model_excludes_var_keyword_from_parameters() (+2 more)

### Community 226 - "test_review_2026_11_04_core.py"
Cohesion: 0.06
Nodes (22): infer_bounds_for_multistart(), merge_bounds(), _data(), _exp(), test_auto_bounds_user_lower_above_inferred_upper_fits(), test_bounds_length_mismatch_raises_clear_error(), test_confidence_band_large_parameter(), test_curve_fit_large_result_indexing() (+14 more)

### Community 227 - "analyze_source_transfers"
Cohesion: 0.13
Nodes (4): analyze_source_transfers(), compare_transfer_reduction(), TestTransferProfiling, test_p09_static_transfer_count_ignores_comments_and_lookalikes()

### Community 229 - "test_review_2026_11_26_b7_codex.py"
Cohesion: 0.10
Nodes (23): configure_for_large_datasets(), large_dataset_context(), test_context_locality_is_documented(), _auto(), _compact_result(), _limit(), test_constant_model_output_is_broadcast_over_the_points(), test_nested_contexts_restore_parent_large_dataset_config() (+15 more)

### Community 230 - "unified_cache.py"
Cohesion: 0.09
Nodes (10): cached_jit(), decorator(), clear_cache(), get_cache_stats(), get_global_cache(), test_agy_p07_clear_cache_drops_jax_traces(), test_c06_cached_jit_hashes_function_source_once(), test_cached_jit_uses_mocked_jit() (+2 more)

### Community 231 - "._validate_and_convert_arrays"
Cohesion: 0.06
Nodes (3): TestEdgeCases, TestFastModeVsFullMode, TestValidateAndConvertArrays

### Community 233 - "_capture_minpack_log"
Cohesion: 0.08
Nodes (3): _capture_minpack_log(), TestStabilityAutoMode, TestStabilityCheckMode

### Community 234 - "integration/test_integration.py"
Cohesion: 0.06
Nodes (3): TestChunkingAccuracy, TestEndToEndValidation, exponential()

### Community 235 - "auto_global workflow (global optimization, bounds required)"
Cohesion: 0.08
Nodes (32): Multi-start worker thread pool sized by min(n_starts, visible devices), _select_worker_count (nlsq/global_optimization/multi_start.py), Bounds required for Robust/Quality presets, Quality preset (auto_global, n_starts=20, tol 1e-10), Robust preset (auto_global, n_starts=10, tol 1e-8), michaelis_menten example model, auto_global workflow (global optimization, bounds required), CMAESConfig (nlsq.global_optimization) (+24 more)

### Community 236 - "auto_select_algorithm"
Cohesion: 0.09
Nodes (7): auto_select_algorithm(), test_algorithm_selector_scalar_p0(), test_a08_one_nan_does_not_change_the_data_recommendations(), TestAutoSelectAlgorithm, TestSNRIndependentOfXOrder, test_algorithm_selection_is_unit_invariant(), test_auto_select_algorithm_accuracy_on_noisy_data()

### Community 238 - "phases/checkpoint.py"
Cohesion: 0.09
Nodes (10): check_checkpoint_dataset(), _arr(), _find_lbfgs_state(), read_checkpoint_array(), read_checkpoint_bytes(), read_checkpoint_scalar(), _crafted(), test_hybrid_checkpoint_rejects_huge_bytes_dataset() (+2 more)

### Community 239 - "GPUMemoryEstimator"
Cohesion: 0.09
Nodes (5): cleanup_memory(), get_cached_devices(), GPUMemoryEstimator, TestGPUMemoryDetection, TestMemoryCleanup

### Community 240 - "replace_plt_show"
Cohesion: 0.08
Nodes (4): find_figure_variable(), replace_plt_show(), TestNotebookUtilsReviewRegressions, TestPltShowReplacement

### Community 242 - "test_conditioning_helpers.py"
Cohesion: 0.12
Nodes (19): _chunks(), _data(), exp_decay(), _normal_equations(), _row(), test_error_norms_values_on_synthetic_inputs(), test_error_norms_zero_reference_covariance(), test_mp_gn_step_matches_float64_gauss_newton_step() (+11 more)

### Community 243 - "Adaptive Hybrid Streaming section"
Cohesion: 0.10
Nodes (28): Adaptive Hybrid Streaming section, nlsq.adaptive_hybrid_streaming docs page, nlsq.hybrid_streaming_config docs page, Defense Layer 2: adaptive warmup step size, Defense Layer 3: cost-increase guard, Defense presets (defense_strict, defense_relaxed, defense_disabled), 4-layer defense strategy against warmup divergence, Four-phase adaptive hybrid streaming optimizer (Phase 0-3) (+20 more)

### Community 244 - "test_trf_dataclasses.py"
Cohesion: 0.08
Nodes (4): BoundsContext, StepContext, TestBoundsContext, TestStepContext

### Community 245 - "test_review_2026_11_26_b6_stability.py"
Cohesion: 0.10
Nodes (24): _model(), _singular_normal_matrix(), test_apply_automatic_fixes_keeps_infinite_p0(), test_apply_automatic_fixes_rescales_data_with_nonfinite_entries(), test_check_and_fix_jacobian_accepts_numpy_and_integer(), test_cholesky_fallback_keeps_the_sign_of_small_eigenvalues(), test_fallback_never_invents_the_parameter_count(), test_health_report_with_complex_plugin_data_is_strict_json() (+16 more)

### Community 246 - "TestConvergenceGuarantees"
Cohesion: 0.06
Nodes (4): TestConsistencyAcrossRuns, TestConvergenceGuarantees, model(), TestEdgeCases

### Community 247 - "test_svd_fallback_fast.py"
Cohesion: 0.11
Nodes (7): test_compute_svd_with_fallback_cpu_path(), _fake_svd(), test_compute_svd_with_fallback_cuda_ffi_error(), test_compute_svd_with_fallback_nan_result_falls_back(), test_compute_svd_with_fallback_numpy_last_resort(), test_finite_check_catches_non_finite_in_any_single_factor(), TestIsGpuError

### Community 248 - "Materials Science Applications (how-to)"
Cohesion: 0.09
Nodes (30): First-order decay model, Materials Science Applications (how-to), Arrhenius rate model, Burgers viscoelastic model, Cole-Cole dielectric relaxation model, Havriliak-Negami relaxation model, Hollomon equation model, Kissinger peak (DSC) model (+22 more)

### Community 249 - "Performance Optimization Guide"
Cohesion: 0.08
Nodes (32): Expected performance vs SciPy, Migrating from SciPy curve_fit, Performance Optimization Guide, Batch fitting of many datasets, CurveFit class reuses JIT compilation, fit_large_dataset, GPU vs CPU crossover by dataset size, Jacobian AD mode (auto/fwd/rev) (+24 more)

### Community 250 - "run_notebooks.py"
Cohesion: 0.10
Nodes (12): _collect_notebooks(), _execute_notebook(), _get_output_path(), _kernel_env(), main(), _notebook_id(), _patch_localinterfaces(), _relative_to_notebooks() (+4 more)

### Community 251 - "LossFunctionsJIT"
Cohesion: 0.06
Nodes (17): _arctan1(), _arctan2(), _calculate_cost(), _cauchy1(), _cauchy2(), _huber1(), _huber2(), LossFunctionsJIT (+9 more)

### Community 252 - "CallbackChain"
Cohesion: 0.09
Nodes (11): CallbackBase, CallbackChain, test_callback_base_close(), test_callback_chain(), test_callback_chain_close(), test_callback_chain_stops_on_exception(), test_callback_chain_closes_every_callback_despite_a_failure(), test_callback_chain_stop_is_or_combined() (+3 more)

### Community 253 - "test_review_2026_11_18_r2_f6_diagnostics.py"
Cohesion: 0.10
Nodes (13): _format_model_health_summary(), _json_safe(), _model_health_to_dict(), ModelHealthReport, _ok(), _Plugin, test_p07_config_rejects_one_sample_stagnation_window_and_big_sloppy(), test_p07_float32_gradient_norm_does_not_overflow() (+5 more)

### Community 254 - "._setup_functions"
Cohesion: 0.11
Nodes (11): AutoDiffJacobian, jac_func(), masked_jac(), no_mask_jac(), wrap_func(), wrap_func(), jac_1d_transform(), jac_2d_transform() (+3 more)

### Community 255 - "fallback.py"
Cohesion: 0.04
Nodes (23): _attempt_cost(), _fitted_params(), _is_noop(), _keep_best(), _loss_funcs(), _mark_unsuccessful(), _presolve_args(), _propose() (+15 more)

### Community 256 - "CMAESDiagnostics"
Cohesion: 0.09
Nodes (3): CMAESDiagnostics, test_fitness_improvement_is_none_for_non_finite_endpoint(), TestCMAESDiagnostics

### Community 257 - "cmaes_optimizer.py"
Cohesion: 0.04
Nodes (26): _bipop_final_reason(), _check_chunk_invariance(), _chunk_samples(), CMAESPreempted, _create_fitness_function(), fitness_population_batched(), fitness_population_jit(), fitness_single() (+18 more)

### Community 259 - "test_multistart_integration.py"
Cohesion: 0.10
Nodes (7): exponential_model(), generate_test_data(), linear_model(), TestEdgeCases, TestEndToEndWorkflows, TestIntegrationBetweenComponents, TestPerformance

### Community 260 - "test_review_2026_11_16_root_r1.py"
Cohesion: 0.06
Nodes (20): _FakeBar, _model(), spy_fit_with_strategy(), spy(), test_callback_chain_failure_does_not_starve_later_callbacks(), test_check_gpu_availability_warns_when_backend_fails(), test_configure_for_large_datasets_keeps_safety_factor(), test_fit_honours_explicit_strategy_at_both_sizes() (+12 more)

### Community 261 - "ml_integration_tutorial.py"
Cohesion: 0.09
Nodes (14): compute_energy_std(), CorrectionMLP, create_train_state(), damped_oscillator_ode(), euler_integrate(), step(), exponential_decay(), oscillator_model() (+6 more)

### Community 262 - "nlsq.stability docs page"
Cohesion: 0.11
Nodes (25): nlsq.utils.validators.InputValidator (API page), nlsq.utils.validators.validate_inputs (API page), Feature Modules section (callbacks, stability, fallback, recovery, bounds, parameter estimation), Utilities and Infrastructure section (config, device, validators, caching, logging, types, result), nlsq.diagnostics docs page, nlsq.fallback docs page (automatic retry strategies), nlsq.recovery docs page (optimization failure recovery), Five ordered recovery strategies (perturbation, algorithm switching, regularization, reformulation, multi-start) (+17 more)

### Community 263 - "curve_fit function (main user-facing API)"
Cohesion: 0.09
Nodes (30): Core API section, nlsq.least_squares docs page, nlsq.core.least_squares module (core least squares solver), nlsq.loss_functions API page, nlsq.core.loss_functions module (robust loss functions for outliers), nlsq.minpack docs page (main curve_fit API), curve_fit function (main user-facing API), CurveFit class (+22 more)

### Community 264 - "nlsq.constants module docs"
Cohesion: 0.07
Nodes (28): Trust Region Reflective (TRF), nlsq.config module docs, Configuration management and environment setup, nlsq.constants module docs, DEFAULT_FTOL, DEFAULT_GTOL, DEFAULT_XTOL, MAX_CONDITION_NUMBER (+20 more)

### Community 265 - "result_enhancements_demo.py"
Cohesion: 0.09
Nodes (12): example1_statistical_properties(), exponential(), example2_backward_compatibility(), linear(), example3_confidence_intervals(), example4_prediction_intervals(), quadratic(), example5_visualization() (+4 more)

### Community 266 - "NullProfiler"
Cohesion: 0.11
Nodes (4): NullProfiler, TestNullProfilerGetTimingData, TestNullProfilerTimeConversion, TestNullProfilerTimeOperation

### Community 268 - "_hits_bound"
Cohesion: 0.14
Nodes (6): _hits_bound(), _ulp(), TestRound11, TestRound7HitsBound, TestRound8HitsBound, TestRound9HitsBound

### Community 270 - "test_r4_validation.py"
Cohesion: 0.13
Nodes (7): data(), _exp(), _fit(), _logistic(), TestCmaesNonFinite, TestOptionValidation, TestSilentFailureWarnings

### Community 271 - "test_cmaes_review_2026_11_07.py"
Cohesion: 0.14
Nodes (7): _fitness(), _lin(), test_cmaes_excludes_masked_data_with_correlated_sigma(), TestBipopScaleAware, TestMultiDimXdataStreaming, model(), TestTwoDimSigma

### Community 273 - "re"
Cohesion: 0.13
Nodes (12): _code_cell(), configure_matplotlib_inline(), configure_notebook_matplotlib(), convert_directory(), has_matplotlib_import(), has_matplotlib_magic(), main(), notebook_to_script() (+4 more)

### Community 274 - "custom_algorithms_advanced.py"
Cohesion: 0.11
Nodes (15): asymmetric_loss(), constrained_loss(), exponential(), exponential_mse_loss(), fit_single_dataset(), residual(), step(), gradient_descent_momentum() (+7 more)

### Community 275 - "regenerate_notebooks.py"
Cohesion: 0.10
Nodes (12): banner_script_to_notebook(), _clean_script_code(), create_notebook_cell(), extract_docstring(), extract_title_from_docstring(), _is_main_guard(), _is_script_only(), main() (+4 more)

### Community 276 - "test_benchmark_memory.py"
Cohesion: 0.09
Nodes (6): create_psutil_mock(), TestAdaptiveTTLBenchmark, high_frequency_queries(), TestMemoryManagerOverhead, TestPhase2CumulativeImprovements, TestPhase2LRUMemoryPool

### Community 277 - "test_main_paths.py"
Cohesion: 0.10
Nodes (11): test_handle_batch_cli_error(), _raise(), test_handle_batch_failure(), test_handle_config_file_exists(), test_handle_fit_error_paths(), _raise(), test_handle_fit_result_none(), test_handle_gui_import_error() (+3 more)

### Community 279 - "TestDefenseLayersCurveFitIntegration"
Cohesion: 0.07
Nodes (4): TestBackwardCompatibility, linear_model(), TestDefenseLayersCurveFitIntegration, simple_model()

### Community 280 - "test_exact_lm_prototype.py"
Cohesion: 0.12
Nodes (22): collinear_model(), data(), default_run(), exp_model(), run(), test_accepted_step_cannot_push_lambda_past_ceiling(), test_budget_ends_max_nfev_with_exact_pass_count(), test_convergence_beats_budget() (+14 more)

### Community 281 - "test_review_2026_11_18_f3_hybrid.py"
Cohesion: 0.08
Nodes (30): reset_defense_telemetry(), _data(), _model(), _optimizer(), test_four_arg_and_keyword_callbacks_still_called(), test_legacy_three_arg_callback_rejected_up_front(), test_rates_in_range_after_curve_fit_hybrid_streaming(), test_rates_in_range_after_real_hybrid_fit() (+22 more)

### Community 282 - "test_profile_fit_paths.py"
Cohesion: 0.06
Nodes (31): _case(), _rec(), test_finalize_exact_fit_has_zero_best_cost(), test_finalize_ignores_nan_when_finding_the_best_cost(), test_finalize_ranks_nothing_when_every_cost_is_non_finite(), test_jitted_core_cannot_win_the_headline(), test_markdown_carries_required_caveats(), test_markdown_excluded_line_names_the_batch() (+23 more)

### Community 283 - "Large Dataset Tutorial (handle_large_data)"
Cohesion: 0.11
Nodes (27): Large Dataset Tutorial (handle_large_data), AdaptiveHybridStreamingOptimizer, curve_fit_large, estimate_memory_requirements, HybridStreamingConfig, Large dataset challenges (memory, complexity, stability), LargeDatasetFitter, LDMemoryConfig (+19 more)

### Community 284 - "data"
Cohesion: 0.09
Nodes (23): sigma, x, y, z, delimiter, encoding, missing_values, skip_header (+15 more)

### Community 287 - "exponential_model"
Cohesion: 0.08
Nodes (6): exponential_model(), generate_test_data(), TestAPIExports, TestCurveFitLargeMultistart, TestCurveFitMultistart, TestFitFunction

### Community 289 - "test_exact_cov_accuracy.py"
Cohesion: 0.15
Nodes (16): _basis(), _check(), _controlled(), _eig_retained(), _full_jac(), _linear(), model(), _quiet() (+8 more)

### Community 290 - "ndarray"
Cohesion: 0.18
Nodes (6): _attach_methods(), estimate_p0_gaussian(), estimate_p0_lorentzian(), estimate_p0_power_law(), estimate_p0_sigmoid(), test_power_law_p0_overflow_falls_back()

### Community 291 - "sparse_parameter_selection_model"
Cohesion: 0.07
Nodes (7): dense_exponential_model(), sparse_parameter_selection_model(), TestSparseAutoSelection, TestSparseConvergence, TestSparseDetection, TestSparseDiagnostics, TestSparsePerformance

### Community 295 - "NLSQ API Reference (module toctree)"
Cohesion: 0.08
Nodes (28): NLSQ API Reference (module toctree), Command-Line Interface section (nlsq fit, batch, info, gui), Qt Desktop GUI section (PySide6, pyqtgraph), nlsq.cli docs page, nlsq batch command, nlsq.cli.commands, nlsq config command, nlsq.cli.data_loaders (+20 more)

### Community 296 - "CallbackBase"
Cohesion: 0.08
Nodes (25): nlsq.callbacks module docs, Callback interface callback(iteration, cost, params, info), CallbackBase, CallbackChain, EarlyStopping, IterationLogger, ProgressBar, StopOptimization (+17 more)

### Community 297 - "ADR index and template"
Cohesion: 0.09
Nodes (26): nlsq.utils.diagnostics API doc, ConvergenceMonitor, get_diagnostics / reset_diagnostics, OptimizationDiagnostics, ADR-004: Parameter Unpacking Simplification, masked_residual_func (least_squares.py), ADR-005: JAX Autodiff for Gradient Computation, Finite-difference gradients (replaced) (+18 more)

### Community 298 - "fit_large_dataset"
Cohesion: 0.15
Nodes (12): fit_large_dataset(), test_advanced_large_dataset(), _data(), _fitter(), _flag_records(), _model(), test_failed_multi_chunk_fit_is_flagged(), test_fit_with_progress_carries_the_flag() (+4 more)

### Community 299 - "main_plot"
Cohesion: 0.08
Nodes (26): alpha, enabled, level, alpha, capsize, label, marker, show_errorbars (+18 more)

### Community 300 - "callbacks_demo.py"
Cohesion: 0.14
Nodes (9): BestParameterTracker, example1_progress_bar(), example2_iteration_logging(), example3_early_stopping(), example4_callback_chain(), example5_custom_callback(), exponential_decay(), generate_sample_data() (+1 more)

### Community 301 - "test_review_2026_11_11_callbacks_cmaes_p0.py"
Cohesion: 0.15
Nodes (15): _data(), _f(), test_callback_chain_forwards_kwonly_children(), kw(), test_callback_kwonly_stop_optimization_aborts_fit(), test_callback_signature_styles_called_once_per_iteration(), test_callback_stop_optimization_fires_with_arbitrary_names(), test_callback_with_arbitrary_param_names_is_called() (+7 more)

### Community 303 - "test_core_review_2026_10_29.py"
Cohesion: 0.07
Nodes (14): _closure_aware_changed(), _data(), _model(), _model_np(), _r2(), TestFlengthSmallerThanData, TestMaskedModelDomainReverseMode, TestMethodArgumentForwarding (+6 more)

### Community 304 - "test_global_review_2026_10_29.py"
Cohesion: 0.10
Nodes (6): _linear(), TestCallbackIsolatedPerStart, m(), TestCMAESSeedRecorded, TestMultistartDoesNotImposeInferredBounds, TestTournamentPenalisesFailedBatches

### Community 305 - "._run"
Cohesion: 0.11
Nodes (5): _expected_safe_script_name(), _resolved(), savefig_spy(), TestFileLikeTargets, TestPatchSavefigContainment

### Community 306 - "global_optimization/checkpoint.py"
Cohesion: 0.12
Nodes (11): compute_fingerprint(), deserialize_evosax_state(), deserialize_key(), _hash_array(), serialize_evosax_state(), serialize_key(), _make_evosax_state(), test_compute_fingerprint_config_hash_changes_with_sigma() (+3 more)

### Community 307 - "TestValidatorIntegration"
Cohesion: 0.07
Nodes (4): TestEnableStabilityMultiVariable, f(), TestValidatorIntegration, model()

### Community 308 - "nlsq.diagnostics.IssueCategory"
Cohesion: 0.09
Nodes (25): nlsq.diagnostics.create_health_report, nlsq.diagnostics.get_recommendation, nlsq.diagnostics.GradientMonitor, HealthStatus.CRITICAL, nlsq.diagnostics.HealthStatus, HealthStatus.HEALTHY, HealthStatus.WARNING, nlsq.diagnostics.IdentifiabilityAnalyzer (+17 more)

### Community 309 - "nlsq.large_dataset docs page"
Cohesion: 0.11
Nodes (24): nlsq.streaming.large_dataset.estimate_memory_requirements (API page), nlsq.streaming.large_dataset.fit_large_dataset (API page), nlsq.streaming.large_dataset.LargeDatasetFitter (API page), Large Dataset API Reference, DatasetStats (n_points, n_params, total_memory_estimate_gb, recommended_chunk_size, n_chunks), Large Dataset Support section, nlsq.large_dataset docs page, curve_fit_large (as used in large_dataset examples) (+16 more)

### Community 310 - "test_adaptive_hybrid_active_set_perf.py"
Cohesion: 0.16
Nodes (10): _cfg(), _compile_counter(), _data(), _model(), _np_model(), _ssr(), TestActiveBoundsGaussNewton, TestLbfgsStepJitted (+2 more)

### Community 311 - "custom_model_template.py"
Cohesion: 0.09
Nodes (10): bounds(), damped_oscillator(), estimate_exponential_p0(), estimate_gaussian_p0(), estimate_p0(), exponential_decay(), gaussian_peak(), power_law() (+2 more)

### Community 312 - "_env_flag"
Cohesion: 0.07
Nodes (11): _env_flag(), _is_positive_count(), set_jacobian_mode(), _warn_unconsumed_env(), _FakeJaxConfig, test_disable_persistent_cache_true(), test_empty_nlsq_cache_dir_means_unset(), test_env_flag_falsy() (+3 more)

### Community 314 - "._validate_sigma"
Cohesion: 0.10
Nodes (4): test_r2_s4_covariance_pd_check_only_in_validation_path(), test_w5_indefinite_covariance_sigma_rejected(), test_w5_valid_covariance_sigma_accepted(), TestValidateSigma

### Community 315 - "workflow_config_template.yaml"
Cohesion: 0.10
Nodes (23): HybridStreamingConfig defense presets (strict, relaxed, scientific_default, disabled), 4-Layer Defense Strategy for L-BFGS warmup divergence, Common Workflows (YAML patterns), nlsq batch command (one workflow file per dataset), Multi-start and memory limits are Python-only (no YAML equivalent), Warm-start refinement with Hybrid strategy and defense_strict, YAML Configuration Structure, hybrid_streaming YAML section read only by GUI (+15 more)

### Community 317 - "ProgressBar"
Cohesion: 0.13
Nodes (13): ProgressBar, test_curve_fit_with_progress_callback(), test_progressbar_creation(), test_progressbar_updates(), test_progressbar_without_tqdm(), _data(), _model(), test_iteration_logger_reusable_after_close() (+5 more)

### Community 318 - "TRFProfiler"
Cohesion: 0.13
Nodes (3): TRFProfiler, test_profiler_uses_monotonic_clock(), TestTRFProfilerTimeConversion

### Community 321 - "validate_group_variance_config"
Cohesion: 0.11
Nodes (3): validate_group_variance_config(), TestValidateGroupVarianceConfig, test_group_variance_indices_reject_bool()

### Community 322 - "SparseJacobianComputer"
Cohesion: 0.04
Nodes (20): analyze_sparse_jacobian_memory_savings(), _autodiff_jacobian(), _normalize_xdata(), _reject_complex(), SparseJacobianComputer, test_callable_jacobian_applies_mask_like_fd_branch(), test_callable_jacobian_correct_shape_and_masked_chunks(), test_callable_jacobian_wrong_row_count_rejected() (+12 more)

### Community 323 - "test_review_2026_11_04c_chunked_fixes.py"
Cohesion: 0.09
Nodes (12): _chunk_counter(), cf(), est(), _data_2d(), _lin(), _lin2d(), test_chunked_2d_matches_full_batch_with_chunk_size_and_sigma(), test_chunked_2d_retry_path() (+4 more)

### Community 324 - "test_cg_solver.py"
Cohesion: 0.06
Nodes (5): TestCGAutoSelection, TestCGConfiguration, TestCGMemoryEfficiency, TestCGRobustness, TestCGSolverCorrectness

### Community 325 - "test_review_2026_11_11_hybrid_round7.py"
Cohesion: 0.14
Nodes (8): data(), _expd(), _expd_np(), _hyb(), TestCallbackContract, cb(), TestStatusAndCounts, TestZeroP0ExtremeScale

### Community 326 - "Basic Data (tutorial)"
Cohesion: 0.12
Nodes (21): Package Overview (tutorial), Dependency Graph (curve_fit, fit, curve_fit_large, diagnostics routing), Lazy Loading of Specialty Modules, nlsq Module Hierarchy, Basic Data (tutorial), Data Requirements (x, y, p0), Multi-dimensional X (tuple xdata), Missing Data Handling (mask or nan_policy) (+13 more)

### Community 327 - "test_review_2026_11_18_f2_core.py"
Cohesion: 0.09
Nodes (19): test_agy_one_parameter_1d_analytic_jacobian(), test_agy_reused_optimizer_honours_new_jacobian_mode(), test_c02_nonfinite_jacobian_repair_does_not_report_gtol_success(), model(), test_p02_arctan_rho2_does_not_overflow(), test_p02_direct_route_rejects_invalid_jacobian_mode(), test_p02_finite_difference_jacobian_with_large_ydata_offset(), test_p02_huber_grad_at_zero_is_finite() (+11 more)

### Community 328 - "TestSparseJacobianEdgeCases"
Cohesion: 0.08
Nodes (3): TestDetectJacobianSparsity, func(), TestSparseJacobianEdgeCases

### Community 329 - "issue-tracker.md"
Cohesion: 0.10
Nodes (18): ADR docs (docs/adr) and flagging ADR conflicts, Before exploring, read these, Domain Docs, File structure, Flag ADR conflicts, GLOSSARY.md / GLOSSARY-MAP.md convention, Use the glossary's vocabulary, Native GitHub issue dependencies (blocked-by) and sub-issues (+10 more)

### Community 330 - "CMAESOptimizer"
Cohesion: 0.11
Nodes (21): BIPOPRestarter, center_samples_around_p0, CMA-ES memory helpers (estimate_cmaes_memory_gb, auto_configure_cmaes_memory, compute_default_popsize), CMAESConfig, CMAESDiagnostics, CMAESOptimizer, CMAESPreempted, get_sampler (+13 more)

### Community 331 - "NLSQ Performance Tuning Guide"
Cohesion: 0.11
Nodes (17): NLSQ Optimization Case Study: When to Stop Optimizing, NumPy-JAX conversion reduction in trf.py (8% win), Profiling breakdown: JIT compilation dominates first run, validate_curve_fit_inputs complexity refactor (62 to ~12), Custom analytical Jacobian via jac argument, NLSQ Performance Tuning Guide, When to use GPU (1M+ points) vs CPU, Lazy imports (cold start 1084ms to 620ms) (+9 more)

### Community 332 - "How Curve Fitting Works"
Cohesion: 0.10
Nodes (21): Reuse CurveFit class to avoid JIT recompilation, First-run JIT compilation cost vs cached calls, Convergence criteria (gtol, ftol, xtol, max iterations), Parameter covariance s^2 (J^T J)^-1, How Curve Fitting Works, Goodness of fit (R-squared, reduced chi-squared), Jacobian matrix (computed by JAX autodiff), Least squares objective (sum of squared residuals) (+13 more)

### Community 333 - "resource_limits"
Cohesion: 0.12
Nodes (7): _accelerator_backend_active(), _current_virtual_memory_bytes(), resource_limits(), signal_handler(), ResourceLimitError, _warm_jax_cpu_runtime(), TestResourceLimits

### Community 335 - "test_residual_group_label_validation.py"
Cohesion: 0.20
Nodes (11): _validate_group_labels(), _data(), _DeviceLikeArray, _model(), test_helper_accepts_jax_array_and_plain_list(), test_helper_accepts_valid_labels(), test_helper_copies_only_the_label_column(), test_helper_rejects_1d_without_converting() (+3 more)

### Community 337 - "test_trf_internal_helpers.py"
Cohesion: 0.16
Nodes (10): _make_optimizer(), test_check_convergence_criteria_branches(), test_evaluate_step_acceptance_accepts(), fun(), jac(), test_evaluate_step_acceptance_nonfinite_rejects(), test_evaluate_step_acceptance_with_loss_and_jac_scale(), test_log_iteration_callback_converts_types() (+2 more)

### Community 338 - "test_compare_adapters.py"
Cohesion: 0.14
Nodes (9): _require(), test_available_adapters_recover_truth_on_exp_decay(), test_batch_cost_matches_single_fit_cost(), test_bounded_fit_respects_bounds(), test_core_dependencies_are_available(), test_every_adapter_reports_availability_with_reason(), test_jaxopt_stops_at_the_optimum_on_large_n(), test_nlsq_adapters_reach_the_path_they_are_named_for() (+1 more)

### Community 339 - "test_review_2026_11_26_b1_r2.py"
Cohesion: 0.18
Nodes (10): _line(), _slope(), test_auto_bounds_ignore_rows_omitted_for_nan_sigma(), test_builtin_models_accept_numeric_sequences(), test_callback_stop_prevents_the_auto_bounds_refit(), test_configured_hybrid_rejects_any_false_compute_covariance(), test_return_eval_of_a_constant_model_has_one_value_per_row(), test_row_filter_does_not_copy_a_covariance_sigma() (+2 more)

### Community 340 - "AdaptiveHybridStreamingOptimizer"
Cohesion: 0.08
Nodes (22): Global Optimization section (multi-start with LHS, Sobol, Halton), AdaptiveHybridStreamingOptimizer, Defense layer presets (strict/relaxed/disabled/scientific_default), DefenseLayerTelemetry, Checkpointing and fault tolerance, get_defense_telemetry, HybridStreamingConfig, ParameterNormalizer (+14 more)

### Community 341 - "AdaptiveHybridStreamingOptimizer"
Cohesion: 0.07
Nodes (33): nlsq.streaming.adaptive_hybrid.DefenseLayerTelemetry (API page), nlsq.streaming.adaptive_hybrid.get_defense_telemetry (API page), nlsq.streaming.adaptive_hybrid.reset_defense_telemetry (API page), nlsq.streaming.strategy docs page, build_large_strategy(kind, config, **common), Strategy.fit (kwargs translation), nlsq.streaming.telemetry docs page (defense layer telemetry), DefenseLayerTelemetry (+25 more)

### Community 343 - "TestSelectorAnalysis"
Cohesion: 0.15
Nodes (4): _lin(), TestIntegerOverflow, TestMergeBoundsValidation, TestSelectorAnalysis

### Community 344 - "precision/test_f1_round2_2026_11_18.py"
Cohesion: 0.12
Nodes (9): test_custom_estimator_receives_only_finite_observations(), est(), model(), test_data_analysis_snr_and_zeros_are_unit_invariant(), test_estimation_with_multifeature_x_returns_finite_p0(), test_finite_filter_respects_points_first_multifeature_x(), test_inverted_bounds_rejected_for_every_normalization_strategy(), test_merge_bounds_rejects_wrong_shape_user_bounds() (+1 more)

### Community 345 - "nlsq.streaming.large_fit docs page (Auto, InMemory, Chunked, Hybrid, Exact strategies; Multistart; fit_with_strategy)"
Cohesion: 0.16
Nodes (18): nlsq package API overview page, nlsq.curve_fit (primary entry point), nlsq.curve_fit_large (primary entry point), nlsq.fit (primary entry point), Drop-in replacement for scipy.optimize.curve_fit with JAX GPU/TPU acceleration, nlsq.streaming.exact_lm docs page (ExactSolverError), Exact chunk-accumulated Levenberg-Marquardt (accumulates J^T J, J^T r, cost in float64; O(p^2) state), ExactSolverError (+10 more)

### Community 346 - "Custom Models (tutorial)"
Cohesion: 0.14
Nodes (19): Built-in Models (tutorial), nlsq.core.functions module, exponential_decay model, gaussian model, lorentzian model, power_law model, sigmoid model, Custom Models (tutorial) (+11 more)

### Community 347 - "NLSQ Notebook Introduction Templates (README)"
Cohesion: 0.14
Nodes (19): Getting Started Category Template, Glossary for Beginners (curve fitting, parameters, residuals, covariance), Common First-Time Questions section, Core Tutorials Category Template, Common Pitfalls section (symptom/cause/solution), Learning Path (Getting Started -> Core -> Advanced), Performance Considerations section, Advanced Topics Category Template (+11 more)

### Community 348 - "estimate_memory_requirements"
Cohesion: 0.13
Nodes (3): demo_memory_estimation(), estimate_memory_requirements(), TestMemoryEstimation

### Community 349 - "fitting"
Cohesion: 0.18
Nodes (10): surface_2d.txt dataset (2D Gaussian, 900 points x y z sigma), sample_surface_ascii.txt fixture (5x5 2D surface x y z sigma), metadata, description, version, workflow_name, model, function (+2 more)

### Community 350 - "visualization"
Cohesion: 0.10
Nodes (20): family, math_fontset, size, alpha, bins, edgecolor, enabled, show_normal_fit (+12 more)

### Community 353 - "quick_sitecustomize/sitecustomize.py"
Cohesion: 0.16
Nodes (13): _cap_size(), _capped_num(), _patch_jax(), geomspace_patched(), linspace_patched(), logspace_patched(), _patch_numpy(), geomspace_patched() (+5 more)

### Community 354 - "core.py"
Cohesion: 0.15
Nodes (6): NotebookError, NotebookReadError, NotebookValidationError, NotebookWriteError, read_notebook(), validate_notebook_structure()

### Community 355 - "test_notebook_transformations.py"
Cohesion: 0.15
Nodes (7): empty_notebook_cells(), notebook_with_display(), notebook_with_display_import(), notebook_with_magic(), notebook_with_matplotlib(), simple_code_cells(), temp_notebook_file()

### Community 356 - "Workflow System Overview"
Cohesion: 0.14
Nodes (16): LargeDatasetFitter (memory_limit_gb chunking), curve_fit_large (auto chunking for GPU memory), workflow="auto" (default memory-aware local optimization), workflow="auto_global" (global optimization, bounds required), Checkpoint and resume only on the CMA-ES route, Workflow System Overview, fit / curve_fit / curve_fit_large engine-selection rules, workflow="hpc" (auto_global + ClusterDetector logging) (+8 more)

### Community 357 - "test_r27_open_items.py"
Cohesion: 0.16
Nodes (11): _exp(), _lin(), _score(), test_chunked_all_fail_p0_none_has_model_width(), test_garbage_jac_string_still_rejected(), test_monotone_descent_is_not_oscillation(), test_plateau_interleaved_alternation_is_oscillation(), test_plot_2d_xdata() (+3 more)

### Community 358 - "33 spec/runtime findings with failing-first regressions"
Cohesion: 0.17
Nodes (11): Duplicate LRU benchmark bodies and normalized dtype pool keys, CMA-ES status reported success unconditionally (findings 05-06, 12), Direct least-squares wrappers ignored data_mask (finding 01), 33 spec/runtime findings with failing-first regressions, Full 5,410-case suite run and test-contract maintenance, Outstanding pooled allocations aliased each other (finding 19), xdist loadgroup scheduling honors serial groups (finding 26), nlsq.caching.memory_manager.clear_memory_pool (autofunction page) (+3 more)

### Community 359 - "nlsq.workflow docs page"
Cohesion: 0.20
Nodes (12): Workflow System section (memory-based strategy selection, unified fit(), presets, YAML config), nlsq.workflow docs page, Dataset-size adaptive tolerance tiers (TINY..MASSIVE), calculate_adaptive_tolerances, create_checkpoint_directory, Memory estimation (data, Jacobian, J^T J, SVD working, peak), MemoryBudget, MemoryBudgetSelector (+4 more)

### Community 360 - "NLSQ CLI Command Demonstrations (README)"
Cohesion: 0.31
Nodes (11): NLSQ CLI Command Demonstrations (README), Batch summary JSON (counts and failures only), data/generate_sample_data.py (seeded generator, np.random.seed(42)), nlsq batch command (parallel thread-pool workflows), nlsq config command (workflow/model templates), nlsq fit command (YAML workflow execution), nlsq info command, JSON result output format (popt, pcov, statistics, convergence) (+3 more)

### Community 361 - "sigmoid"
Cohesion: 0.08
Nodes (8): FittableFunction, poly(), power_law(), _sequence_to_array(), sigmoid(), TestPowerLaw, TestSigmoid, TestSigmoidStability

### Community 362 - ".get_loss_function"
Cohesion: 0.03
Nodes (8): TestLossFunctionsComputation, TestLossFunctionsCorrectness, TestLossFunctionsEdgeCases, TestLossFunctionsIntegration, TestLossFunctionsJAX, cost_fn(), TestLossFunctionsJITBasic, TestLossFunctionsProperties

### Community 363 - "presets.py"
Cohesion: 0.13
Nodes (8): get_preset(), get_preset_description(), get_preset_n_starts(), get_preset_names(), get_preset_tolerances(), get_streaming_preset(), get_streaming_preset_names(), preset_uses_global_optimization()

### Community 364 - ".visit_ImportFrom"
Cohesion: 0.16
Nodes (4): _blocked_numeric_path(), _nlsq_import_ok(), _private_root(), _under()

### Community 365 - "test_r5_fixes.py"
Cohesion: 0.16
Nodes (5): _exp(), TestCmaesKwargValidation, TestCurveFitLargeMethodMessage, TestOverflowWarningThreshold, TestWarningAttribution

### Community 366 - "utils/validators.py"
Cohesion: 0.15
Nodes (6): _bind_call(), forward(), opt(), required(), wrapper(), test_invalid_shapes_return_errors()

### Community 367 - "test_review_2026_11_11_round5.py"
Cohesion: 0.16
Nodes (9): _exp(), _hybrid_data(), _per_point_problem(), test_band_fallback_jacobian_small_parameter_exact(), test_callback_chain_keyword_styles_still_dispatch(), test_exact_nonfinite_y_blames_data(), test_exact_route_per_point_capture_raises_value_error_with_hint(), test_hybrid_config_verbose_zero_silences_fit() (+1 more)

### Community 368 - "exponential_model"
Cohesion: 0.11
Nodes (4): exponential_model(), TestMemoryBasedStrategySelection, TestMethodAutoFunctionality, TestRemovedAPIs

### Community 369 - "test_notebook_integrity.py"
Cohesion: 0.29
Nodes (11): _cells(), _rel(), _source(), test_code_cells_have_no_stored_outputs(), test_long_markdown_cells_keep_their_newlines(), test_no_code_cell_collapsed_to_a_comment(), test_no_empty_cells(), test_no_glued_markdown_heading() (+3 more)

### Community 370 - "Trust Region Reflective Algorithm"
Cohesion: 0.12
Nodes (15): stability parameter modes (False, check, auto), compute_svd_adaptive (deprecated, now full SVD), compute_svd_with_fallback (full deterministic SVD), Technical Note: Removal of Randomized SVD (v0.3.5), randomized_svd (removed, Halko-Martinsson-Tropp), XPCS empirical evidence (D0 error 9.74% vs 30.18%), check_problem_stability, Numerical Stability Guide (+7 more)

### Community 371 - "Concepts & Explanations (index)"
Cohesion: 0.25
Nodes (11): GPU Architecture and Acceleration, Concepts & Explanations (index), _create_warmup_loss_fn (adds variance penalty in L-BFGS warmup), Group Variance Regularization, _gauss_newton_iteration (adds gradient and centering-matrix Hessian), Group variance penalty lambda * sum Var(theta_g), HybridStreamingConfig group variance fields, Choosing lambda (L-curve, physical constraints) (+3 more)

### Community 372 - "Desktop GUI Application (chapter index)"
Cohesion: 0.15
Nodes (18): macOS SIGBUS stability guards (XLA_FLAGS, OMP_NUM_THREADS, MPLBACKEND), Desktop GUI Application (chapter index), Autosave crash recovery (custom model source shown, not run, until Apply), 5-page GUI workflow (Data, Model, Fitting, Results, Export), pip install nlsq[gui] optional extra, GUI keyboard shortcuts (Ctrl+1..5, R, O, S, T, Q), nlsq-gui command, Launching the GUI (tutorial) (+10 more)

### Community 373 - "matplotlib_pyplot"
Cohesion: 0.03
Nodes (44): format_limit(), get_coordinates(), get_random_data(), get_random_parameters(), linear(), save_figure(), cap_samples(), demo_combined_optimization() (+36 more)

### Community 374 - "custom_models.py"
Cohesion: 0.12
Nodes (8): bounds(), damped_oscillator(), damped_oscillator_bounds(), damped_oscillator_estimate_p0(), estimate_p0(), michaelis_menten(), michaelis_menten_bounds(), michaelis_menten_estimate_p0()

### Community 375 - "test_svd_fallback_fast.py"
Cohesion: 0.04
Nodes (14): TestCircularDependencyDetection, TestPackageImports, count_module_dependencies(), detect_circular_deps(), get_module_dependencies(), test_handle_config_value_error(), test_main_dispatch_to_config(), test_main_no_command_prints_help() (+6 more)

### Community 376 - "jacobian_mode_selector"
Cohesion: 0.14
Nodes (3): jacobian_mode_selector(), TestDebugLogging, TestJacobianModeSelector

### Community 377 - "build_warmup_loss"
Cohesion: 0.36
Nodes (13): build_warmup_loss(), _data(), _identity(), _model(), _numpy_loss(), _physical(), test_chunk_parts_reassemble_the_loss(), test_regularization_flag_with_no_groups_adds_nothing() (+5 more)

### Community 378 - "test_performance_regression.py"
Cohesion: 0.17
Nodes (5): load_baseline(), measure_cold_jit(), model(), measure_hot_path(), TestPerformanceRegression

### Community 379 - "sample_workflow.yaml"
Cohesion: 0.11
Nodes (17): export, format, results_file, fitting, method, p0, metadata, dataset_id (+9 more)

### Community 380 - "_assert_single"
Cohesion: 0.17
Nodes (10): _assert_all_inf(), _assert_single(), _gls_fitter(), test_gls_degenerate_contract(), test_gls_nonfinite_inverse_is_not_estimated(), test_hybrid_fully_degenerate_contract(), test_hybrid_perfect_fit_degenerate_stays_inf(), test_nan_jacobian_gives_inf_pcov_on_host_path() (+2 more)

### Community 381 - "test_multistart_r7_fixes.py"
Cohesion: 0.18
Nodes (5): _expd(), _gauss(), TestNanOmitWithoutP0, TestTupleModes, TestUserP0IsACandidate

### Community 383 - "tempfile"
Cohesion: 0.06
Nodes (9): get_jacobian_mode(), test_invalid_config_root_warns_and_uses_default(), test_valid_config_object_keeps_its_mode(), cleanup_env(), temp_config_dir(), TestConfigurationPrecedence, TestNumericalAccuracy, TestBenchmarkConfig (+1 more)

### Community 384 - "test_group_variance_bounds.py"
Cohesion: 0.35
Nodes (10): _config(), _data(), _model(), test_gauss_newton_phase_rejects_out_of_range_group(), test_gn_baseline_cost_includes_group_variance_term(), test_helper_accepts_in_range_and_disabled(), test_helper_rejects_end_past_n_params(), test_production_phase1_rejects_out_of_range_group() (+2 more)

### Community 385 - "validate_lr_schedule_config"
Cohesion: 0.15
Nodes (3): validate_lr_schedule_config(), test_lr_schedule_decay_steps_must_be_integral(), TestValidateLrScheduleConfig

### Community 389 - "TestAlgorithmSelector"
Cohesion: 0.12
Nodes (3): TestAlgorithmSelector, model(), TestIntegration

### Community 390 - "enhanced_error_messages_demo.py"
Cohesion: 0.19
Nodes (6): example_1_max_iterations(), example_2_auto_recovery(), example_3_diagnostic_analysis(), example_4_comparison(), exponential(), fit_with_warnings()

### Community 391 - "audit-synthesis-2026-11-04.md"
Cohesion: 0.15
Nodes (13): GC reentrancy deadlock in identity weakref registry (non-reentrant Lock), threading.RLock fix and subprocess regression test, Unwired private CG advisory/solver subgraph (retained), Collection-time JAX cache isolation fix (finding 32), CG solver zero-RHS and float32 underflow regression, Independent numerical patch review — 2026-11-04, RHS max-abs normalization before CG with strict stopping and dtype-positive floor, Callable identity collision in closure_serial (WeakKeyDictionary equality) (+5 more)

### Community 392 - "Docs release v0.8.0 (docs pass, redirects, benchmarks rewrite)"
Cohesion: 0.19
Nodes (15): Documentation Changelog, curve_fit_large exact full-data streaming default documentation, Exact streaming solver docs (ExactSolverError, 1B-point result), workflow="hpc" documentation correction (PBS only, no SLURM, no auto checkpoint), Large-fit strategy types (Auto, InMemory, Chunked, Hybrid, Exact) and fit_with_strategy, Multi-GPU claims correction (ThreadPoolExecutor multi-start, no sharding), Removed deprecated tutorial redirect pages and REMOVED_PAGE_REDIRECTS hook, Same-device benchmark documentation (api/performance_benchmarks single page) (+7 more)

### Community 393 - "3-Workflow System (auto/auto_global/hpc)"
Cohesion: 0.18
Nodes (16): OptimizeWarning, auto Workflow (memory-aware local optimization, default), auto_global Workflow (memory-aware global optimization, bounds required), hpc Workflow (global + checkpointing, bounds required), Your First Curve Fit (tutorial), fit() (main curve fitting entry point), Initial Guess Tips (p0 required), Getting Started (chapter index) (+8 more)

### Community 394 - "batch_fitting_many_datasets.py"
Cohesion: 0.18
Nodes (8): fit_batched(), fit_loop(), gauss_newton(), step(), main(), make_datasets(), model(), residual()

### Community 395 - "09_gallery_advanced/physics/spectroscopy_peaks.py"
Cohesion: 0.19
Nodes (5): gaussian(), multi_peak_model(), gaussian(), multi_peak_model(), lorentzian()

### Community 396 - "generate_sample_data.py"
Cohesion: 0.17
Nodes (8): damped_oscillator(), exponential_decay(), gaussian(), gaussian_2d(), main(), michaelis_menten(), polynomial(), run_all_demos.sh script

### Community 397 - "confidence_band"
Cohesion: 0.24
Nodes (8): confidence_band(), test_confidence_band_large_parameters(), _page(), _setup(), test_confidence_band_is_not_zero_for_float32_parameters(), test_dense_grid_failure_keeps_results_and_draws_curve_at_data(), test_failed_model_evaluation_does_not_keep_the_previous_curve(), test_status_reports_the_fit_time_sigma_convention()

### Community 398 - "01_basic_fit.yaml"
Cohesion: 0.12
Nodes (15): export, results_file, fitting, ftol, gtol, max_nfev, method, xtol (+7 more)

### Community 399 - "03_custom_model.yaml"
Cohesion: 0.12
Nodes (15): export, results_file, fitting, ftol, gtol, max_nfev, xtol, metadata (+7 more)

### Community 400 - "main_plot"
Cohesion: 0.12
Nodes (16): alpha, enabled, level, alpha, label, marker, show_errorbars, size (+8 more)

### Community 401 - "visualization"
Cohesion: 0.12
Nodes (16): family, size, bins, enabled, show_normal_fit, visualization, active_scheme, dpi (+8 more)

### Community 402 - "visualization"
Cohesion: 0.12
Nodes (16): family, size, bins, enabled, show_normal_fit, visualization, active_scheme, dpi (+8 more)

### Community 403 - "visualization"
Cohesion: 0.12
Nodes (16): family, size, bins, enabled, show_normal_fit, visualization, active_scheme, dpi (+8 more)

### Community 404 - "test_clear_during_compile_does_not_restore_old_entry"
Cohesion: 0.13
Nodes (6): test_clear_during_compile_does_not_restore_old_entry(), test_get_global_cache_concurrent_init(), worker(), test_unified_cache_concurrent_get_or_compile(), worker(), f()

### Community 405 - "polynomial"
Cohesion: 0.15
Nodes (4): polynomial(), TestPolynomial, test_polynomial_rejects_inf_and_longdouble_nan_roundtrips(), test_polynomial_validates_degree()

### Community 407 - "FallbackResult"
Cohesion: 0.12
Nodes (5): nlsq.stability.fallback.FallbackOrchestrator (API page), nlsq.stability.fallback.FallbackResult (API page), nlsq.stability.recovery.OptimizationRecovery (API page), FallbackResult, TestFallbackResult

### Community 408 - "validate_range"
Cohesion: 0.08
Nodes (4): validate_defense_layer_config(), validate_range(), TestValidateDefenseLayerConfig, TestValidateRange

### Community 410 - "test_covariance_characterization.py"
Cohesion: 0.28
Nodes (9): host_svd_forced(), hybrid_dup(), hybrid_wc(), j_dup(), j_wc(), _jac(), model(), model_dup() (+1 more)

### Community 411 - "diagnostics.py"
Cohesion: 0.13
Nodes (5): get_diagnostics(), reset_diagnostics(), TestGlobalFunctions, test_oscillation_threshold_decreases_with_sensitivity(), test_scalar_p0_accepted_for_single_parameter_model()

### Community 414 - "_gls_from_info"
Cohesion: 0.15
Nodes (5): _gls_from_info(), _RecordingLogger, test_gls_condition_number_gate_is_1e12_from_both_sides(), test_gls_gate_ignores_parameter_units(), _unit_diag_info()

### Community 415 - "exponential_model"
Cohesion: 0.15
Nodes (3): exponential_model(), get_process_memory_mb(), TestDecompositionMemory

### Community 416 - "test_decomposition_performance.py"
Cohesion: 0.18
Nodes (3): exponential_model(), generate_benchmark_data(), TestDecompositionAccuracy

### Community 417 - "_two_saves_then_damage"
Cohesion: 0.21
Nodes (7): test_save_does_not_rotate_primary_missing_any_required_fingerprint_field(), test_save_does_not_rotate_primary_missing_fingerprint_attribute(), test_save_does_not_rotate_primary_with_other_fingerprint_and_broken_payload(), test_save_still_rotates_well_formed_checkpoint_of_another_run(), test_save_succeeds_when_primary_dataset_is_replaced_by_group(), damage(), _two_saves_then_damage()

### Community 418 - "streaming/test_review_2026_11_11_round7_sec.py"
Cohesion: 0.23
Nodes (8): _replace(), saved(), _state(), test_jtr_length_mismatch_rejected(), test_non_numeric_dtype_rejected(), test_one_d_jtj_rejected(), test_sparse_jtj_bomb_rejected(), test_sparse_small_chunks_rejected()

### Community 419 - "test_compare_core.py"
Cohesion: 0.13
Nodes (6): test_batch_data_shapes_and_independent_noise(), test_case_cost_averages_a_batch_and_all_converged_requires_every_fit(), test_data_is_deterministic_for_seed(), test_model_numpy_and_jax_agree(), test_residual_cost_is_zero_at_noiseless_truth(), test_time_fit_calls_once_cold_then_repeats_warm()

### Community 420 - "09 Advanced Gallery (Scripts README, fit() + workflow system)"
Cohesion: 0.14
Nodes (15): fit(workflow='auto_global') with n_starts and sampler, Three workflows: auto, auto_global, hpc (scripts), 09 Advanced Gallery (Scripts README, fit() + workflow system), physics/damped_oscillation.py, biology/dose_response.py (EC50/IC50, Hill, 4PL), biology/enzyme_kinetics.py (Michaelis-Menten), biology/growth_curves.py (logistic growth), engineering/materials_characterization.py (stress-strain) (+7 more)

### Community 421 - "main_plot"
Cohesion: 0.13
Nodes (15): alpha, enabled, level, label, linestyle, linewidth, n_points, confidence_band (+7 more)

### Community 422 - ".temporary_allocation"
Cohesion: 0.07
Nodes (7): TestTemporaryAllocation, test_concurrent_pool_checkouts_do_not_raise_or_share_arrays(), __contains__(), test_nested_temporary_allocations_do_not_overwrite_outer_array(), test_telemetry_reader_tolerates_concurrent_record(), __getitem__(), TestIntegration

### Community 423 - "gpu_optimization_deep_dive.py"
Cohesion: 0.21
Nodes (6): benchmark_nlsq(), complex_model(), exponential_model(), fit_one_dataset(), residual(), step()

### Community 424 - "nlsq/types.py"
Cohesion: 0.15
Nodes (9): AggregateStats, CallbackFunction, CheckpointInfo, CommonError, FloatArray, JacobianFunction, LossFunction, MethodLiteral (+1 more)

### Community 426 - "data"
Cohesion: 0.13
Nodes (15): sigma, x, y, z, delimiter, header, data, columns (+7 more)

### Community 428 - "test_dependency_layout.py"
Cohesion: 0.29
Nodes (11): _all_requirements(), _dist_name(), _load_pyproject(), test_bench_group_has_comparison_libraries(), test_core_dependencies_are_exactly_the_runtime_set(), test_dev_group_has_test_lint_docs_build_tools(), test_docs_requirements_cover_docs_packages(), test_gui_extra_declares_toolkit() (+3 more)

### Community 430 - "test_exact_1b_helpers.py"
Cohesion: 0.17
Nodes (6): _args(), test_calibrate_sentinel_gives_stated_displacement(), test_run_fails_when_the_sentinel_is_not_felt(), test_run_small_scale_all_gates_pass(), test_streaming_cost_matches_residual_cost_small(), _verdicts()

### Community 431 - "NLSQ API Reference index"
Cohesion: 0.22
Nodes (13): nlsq.streaming.adaptive_hybrid.AdaptiveHybridStreamingOptimizer (API page), NLSQ API Reference index, nlsq.curve_fit (SciPy-compatible), nlsq.curve_fit_large (exact streaming by default; chunked/hybrid via strategy=), nlsq.CurveFit (reusable JIT-compiled fitting class), nlsq.diagnostics Model Health Diagnostics System (identifiability, gradient health, sloppy model analysis), nlsq.fit (unified preset-based curve fitting, recommended), nlsq.HybridStreamingConfig (configuration with presets) (+5 more)

### Community 432 - "09_gallery_advanced/engineering/sensor_calibration.py"
Cohesion: 0.18
Nodes (5): cubic_model(), linear_model(), quadratic_model(), steinhart_hart(), thermistor_model()

### Community 433 - "main_plot"
Cohesion: 0.14
Nodes (14): alpha, enabled, level, enabled, frameon, location, confidence_band, grid_alpha (+6 more)

### Community 434 - "residuals_plot"
Cohesion: 0.14
Nodes (14): alpha, enabled, marker, show_zero_line, size, std_bands, type, x_label (+6 more)

### Community 435 - "main_plot"
Cohesion: 0.14
Nodes (14): alpha, enabled, level, enabled, frameon, location, confidence_band, grid_alpha (+6 more)

### Community 436 - "residuals_plot"
Cohesion: 0.14
Nodes (14): alpha, enabled, marker, show_zero_line, size, std_bands, type, x_label (+6 more)

### Community 437 - "main_plot"
Cohesion: 0.14
Nodes (14): alpha, enabled, level, enabled, frameon, location, confidence_band, grid_alpha (+6 more)

### Community 438 - "residuals_plot"
Cohesion: 0.14
Nodes (14): alpha, enabled, marker, show_zero_line, size, std_bands, type, x_label (+6 more)

### Community 439 - "data"
Cohesion: 0.14
Nodes (14): sigma, x, y, delimiter, header, data, columns, csv (+6 more)

### Community 440 - "residuals_plot"
Cohesion: 0.14
Nodes (14): alpha, enabled, marker, show_zero_line, size, std_bands, type, x_label (+6 more)

### Community 441 - "residuals_plot"
Cohesion: 0.14
Nodes (14): alpha, enabled, marker, show_zero_line, size, std_bands, type, x_label (+6 more)

### Community 442 - "main_plot"
Cohesion: 0.14
Nodes (14): alpha, enabled, level, enabled, frameon, location, confidence_band, grid_alpha (+6 more)

### Community 443 - "residuals_plot"
Cohesion: 0.14
Nodes (14): alpha, enabled, marker, show_zero_line, size, std_bands, type, x_label (+6 more)

### Community 445 - "residuals_plot"
Cohesion: 0.14
Nodes (14): alpha, enabled, marker, show_zero_line, size, std_bands, type, x_label (+6 more)

### Community 448 - "analyze_bounds_quality"
Cohesion: 0.15
Nodes (5): analyze_bounds_quality(), test_c05_integer_bounds_are_analyzed_like_float_bounds(), test_r2_c04_feasibility_is_checked_on_the_integer_values(), TestAnalyzeBoundsQuality, TestBoundsQuality

### Community 451 - "main_plot"
Cohesion: 0.14
Nodes (14): enabled, color, linewidth, n_points, enabled, location, confidence_band, fit (+6 more)

### Community 453 - "test_review_2026_11_04b_checkpoint.py"
Cohesion: 0.26
Nodes (7): _state(), test_checkpoint_failure_does_not_degrade_fit(), test_checkpoint_permissions_match_normal_file_creation(), test_clipped_chain_state_is_saved(), test_failed_save_keeps_previous_checkpoint(), test_save_does_not_overwrite_file_linked_from_old_temp_path(), test_torn_file_without_marker_is_rejected()

### Community 456 - "large_param_model"
Cohesion: 0.22
Nodes (5): large_param_data(), large_param_model(), simple_model(), model(), small_system_data()

### Community 457 - "09_gallery_advanced/biology/enzyme_kinetics.py"
Cohesion: 0.22
Nodes (4): competitive_inh_fit(), competitive_inhibition(), hill_equation(), michaelis_menten()

### Community 461 - "unittest"
Cohesion: 0.05
Nodes (3): TestModuleImports, TestTelemetryCircularBuffer, TestMemoryManager

### Community 462 - "test_r26_misc.py"
Cohesion: 0.24
Nodes (7): _exp(), test_adj_r_squared_matches_closed_form(), test_auto_method_nonconverged_chunked_fit_returns_not_raises(), test_cli_data_path_resolves_beside_yaml(), test_headerless_csv_with_default_header_keeps_first_row(), test_sampler_dimension_limits(), test_scalar_scipy_bounds_accepted()

### Community 463 - "test_hybrid_2d_x_routes.py"
Cohesion: 0.31
Nodes (9): _cfg(), _data(), _model(), test_fit_streaming_workflow_2d_x(), test_fit_workflow_hybrid_config_2d_x_matches_curve_fit(), test_layout_contract_both_routes_agree(), test_scipy_layout_helper_noop_for_1d_and_transposes_2d(), test_strategy_fit_1d_x_unchanged() (+1 more)

### Community 465 - "compute_svd_with_fallback"
Cohesion: 0.14
Nodes (14): nlsq.stability.svd_fallback.compute_svd_with_fallback (API page), Algorithms and Optimization section (TRF, loss functions, sparse Jacobian, SVD fallback), nlsq.sparse_jacobian API page, detect_sparsity_pattern, SparseJacobianComputer, Automatic sparsity detection and activation threshold, nlsq.svd_fallback docs page, compute_svd_with_fallback (+6 more)

### Community 466 - "NotebookTransformer (abstract base)"
Cohesion: 0.15
Nodes (13): notebook_utils API reference, Cell utilities (has_matplotlib_magic, find_cell_with_pattern, ...), IPythonDisplayImportTransformer, MatplotlibInlineTransformer, NotebookError hierarchy (Read/Write/Validation), NotebookCell / NotebookStats TypedDicts, NotebookTransformer (abstract base), PltShowReplacementTransformer (+5 more)

### Community 467 - "compute_covariance"
Cohesion: 0.22
Nodes (6): compute_covariance(), test_exact_ill_conditioned_warning_threshold(), test_exact_partial_rank_deficient_contract(), test_compute_covariance_cond_overflow_no_runtime_warning(), test_compute_covariance_contract(), test_compute_covariance_overflow_safe()

### Community 468 - "visualization"
Cohesion: 0.15
Nodes (13): family, math_fontset, size, visualization, active_scheme, dpi, enabled, figure_size (+5 more)

### Community 469 - "visualization"
Cohesion: 0.15
Nodes (13): family, math_fontset, size, visualization, active_scheme, dpi, enabled, figure_size (+5 more)

### Community 470 - "visualization"
Cohesion: 0.15
Nodes (13): family, math_fontset, size, visualization, active_scheme, dpi, enabled, figure_size (+5 more)

### Community 471 - "visualization"
Cohesion: 0.15
Nodes (13): family, math_fontset, size, visualization, active_scheme, dpi, enabled, figure_size (+5 more)

### Community 472 - "visualization"
Cohesion: 0.15
Nodes (13): family, math_fontset, size, visualization, active_scheme, dpi, enabled, figure_size (+5 more)

### Community 473 - "data"
Cohesion: 0.15
Nodes (13): comment_char, delimiter, skip_header, sigma, x, y, z, data (+5 more)

### Community 474 - "visualization"
Cohesion: 0.15
Nodes (13): family, math_fontset, size, visualization, active_scheme, dpi, enabled, figure_size (+5 more)

### Community 475 - "visualization"
Cohesion: 0.15
Nodes (13): family, math_fontset, size, visualization, active_scheme, dpi, enabled, figure_size (+5 more)

### Community 477 - "create_checkpoint_directory"
Cohesion: 0.17
Nodes (4): create_checkpoint_directory(), test_checkpoint_directories_in_the_same_second_differ(), test_create_checkpoint_directory_returns_absolute_path(), TestCheckpointDirectoryCreation

### Community 478 - "CLAUDE.md"
Cohesion: 0.18
Nodes (11): Autosave session recovery (1-minute interval), 5-page workflow (Data, Model, Fitting Options, Results, Export), GUI Architecture, GUI Dependencies, nlsq[gui] optional extra (PySide6>=6.10.0, pyqtgraph>=0.14.0), GUI Features, GUI launch methods (nlsq-gui, python -m nlsq.gui_qt, run_desktop), Launching the GUI (+3 more)

### Community 479 - "fitting"
Cohesion: 0.22
Nodes (9): fitting, absolute_sigma, check_finite, ftol, gtol, max_nfev, method, p0 (+1 more)

### Community 481 - "test_review_2026_11_11_cg_trust_region.py"
Cohesion: 0.22
Nodes (10): _exact_tr_step(), step(), _exp_model(), _problem(), test_bounded_curve_fit_on_cg_path_converges(), test_cg_bounds_step_lies_on_boundary_and_matches_exact(), test_cg_step_inside_region_is_gauss_newton(), test_cg_step_lies_on_boundary_and_matches_exact() (+2 more)

### Community 482 - "test_r10_cmaes_direct_nan_policy.py"
Cohesion: 0.30
Nodes (10): _cfg(), _data(), _f(), test_cmaes_rejects_bad_sigma_like_trf(), test_default_policy_raises_on_nan(), test_direct_omit_handles_higher_dimensional_samples(), test_direct_omit_handles_row_wise_multivariable_data(), test_direct_omit_rejects_ambiguous_square_sample_axis() (+2 more)

### Community 484 - "test_rank_deficient_pcov_unchanged"
Cohesion: 0.28
Nodes (5): _assert_rank_deficient_pinv(), _assert_rank_warning(), test_hybrid_partial_rank_deficient_contract(), test_rank_deficient_pcov_unchanged(), test_standard_partial_rank_deficient_contract()

### Community 485 - "test_r2_validation.py"
Cohesion: 0.26
Nodes (9): data(), _fit(), _model(), test_config_rejects_nonfinite_counts(), test_config_still_accepts_valid_counts(), test_exact_accepts_tight_tolerances(), test_exact_rejects_all_tolerances_below_eps(), test_exact_rejects_bad_memory_limit() (+1 more)

### Community 486 - "configure_notebooks.py"
Cohesion: 0.23
Nodes (3): build_pipeline(), main(), process_single_notebook()

### Community 487 - "test_review_2026_11_26_b7_utils.py"
Cohesion: 0.31
Nodes (5): _line(), test_fit_hpc_forwards_sampler_options(), test_prediction_interval_of_exact_fit_with_zero_weight_row(), test_result_evaluates_a_jax_only_model_on_numpy_predictors(), test_zero_dimensional_xdata_is_a_value_error()

### Community 488 - "NLSQ Qt GUI Development Guide"
Cohesion: 0.20
Nodes (12): Lazy loading via __getattr__ in nlsq/__init__.py, gui_qt/ Qt desktop GUI package, NLSQ Qt GUI Development Guide, GUI adapters (fit, data, model, config), AppState (Qt-signal wrapper of SessionState), GUI code review checklist, FitWorker (QThread worker pattern), Qt GUI layered architecture (Pages, AppState, Adapters, SessionState, Core) (+4 more)

### Community 489 - "Kinetics Applications (how-to)"
Cohesion: 0.23
Nodes (11): Kinetics Applications (how-to), Consecutive reactions model, 5-parameter logistic (5PL) dose-response, 4-parameter logistic (4PL) dose-response, Freundlich isotherm model, Hill equation model, Langmuir isotherm model, Michaelis-Menten model (+3 more)

### Community 490 - "04_gallery/engineering/sensor_calibration.py"
Cohesion: 0.18
Nodes (4): polynomial_calibration(), reduced_chi2(), steinhart_hart(), thermistor_model()

### Community 491 - "data"
Cohesion: 0.17
Nodes (12): comment_char, delimiter, skip_header, sigma, x, y, data, ascii (+4 more)

### Community 492 - "data"
Cohesion: 0.17
Nodes (12): sigma, x, y, delimiter, header, skip_header, data, columns (+4 more)

### Community 493 - "residuals_plot"
Cohesion: 0.17
Nodes (12): alpha, enabled, marker, show_zero_line, size, type, x_label, y_label (+4 more)

### Community 494 - "05_weighted_fit.yaml"
Cohesion: 0.17
Nodes (11): export, results_file, metadata, description, version, workflow_name, model, function (+3 more)

### Community 495 - "07_2d_surface_fit.yaml"
Cohesion: 0.17
Nodes (11): export, results_file, metadata, description, version, workflow_name, model, function (+3 more)

### Community 496 - "data"
Cohesion: 0.17
Nodes (12): sigma, x, y, delimiter, header, skip_header, data, columns (+4 more)

### Community 497 - "data"
Cohesion: 0.17
Nodes (12): sigma, x, y, delimiter, header, skip_header, data, columns (+4 more)

### Community 498 - "data"
Cohesion: 0.17
Nodes (12): sigma, x, y, delimiter, header, skip_header, data, columns (+4 more)

### Community 499 - "gaussian_peak.txt dataset (amplitude 10, mu 0.5, sigma 1.2)"
Cohesion: 0.29
Nodes (8): gaussian_peak.txt dataset (amplitude 10, mu 0.5, sigma 1.2), Builtin models from nlsq.functions (linear, exponential_decay, gaussian, ...), Custom model files (jnp function, estimate_p0, bounds hooks), Supported data formats (CSV, ASCII, NPZ, HDF5, 2D surface), gaussian_2d custom model (models/physics_models.py), Model types (builtin, custom, polynomial), sample_ascii.txt fixture (x, y, sigma exponential decay), sample_data_with_nan.txt fixture (NaN and Inf values)

### Community 501 - "_cutoff_last_pcov"
Cohesion: 0.25
Nodes (4): _cutoff_last_pcov(), test_standard_rank_cutoff_is_eps_max_ysize_p_times_s0(), test_standard_rank_cutoff_uses_max_of_ysize_and_p(), test_standard_rank_cutoff_uses_ysize_not_padded_row_count()

### Community 503 - "_Scaled"
Cohesion: 0.18
Nodes (4): _AbstractAwareScaled, _Scaled, model(), model()

### Community 505 - "visualization"
Cohesion: 0.17
Nodes (12): enabled, visualization, active_scheme, dpi, enabled, figure_size, filename_prefix, formats (+4 more)

### Community 518 - "Section 08 Workflow System (Scripts README)"
Cohesion: 0.27
Nodes (11): Section 08 Workflow System (Notebooks README), hpc workflow with checkpoint_dir / checkpoint_interval, MemoryBudget / MemoryBudgetSelector (nlsq.core.workflow), Memory strategies: standard, chunked, streaming, Migration from removed presets (v0.6.3) to workflow + tolerances, Three workflows: auto, auto_global, hpc, Section 08 Workflow System (Scripts README), Memory strategy decision tree (data_gb -> streaming, peak_gb -> chunked, else standard) (+3 more)

### Community 519 - "data"
Cohesion: 0.18
Nodes (11): sigma, x, y, delimiter, header, data, columns, csv (+3 more)

### Community 520 - "04_polynomial_fit.yaml"
Cohesion: 0.18
Nodes (10): export, results_file, metadata, description, version, workflow_name, model, degree (+2 more)

### Community 521 - "08_hdf5_data.yaml"
Cohesion: 0.18
Nodes (10): export, results_file, metadata, description, version, workflow_name, model, model_id (+2 more)

### Community 522 - "main_plot"
Cohesion: 0.18
Nodes (11): linewidth, n_points, enabled, frameon, location, fit, legend, show_grid (+3 more)

### Community 523 - "main_plot"
Cohesion: 0.18
Nodes (11): linewidth, n_points, enabled, frameon, location, fit, legend, show_grid (+3 more)

### Community 524 - "main_plot"
Cohesion: 0.18
Nodes (11): linewidth, n_points, enabled, frameon, location, fit, legend, show_grid (+3 more)

### Community 526 - "test_r3_hybrid_window.py"
Cohesion: 0.39
Nodes (7): _cands(), test_corner_p0_covers_full_box_at_scale_one(), test_corner_p0_preserves_window_width(), test_infinite_bounds_unchanged_and_finite(), test_p0_outside_box_does_not_collapse(), test_wide_finite_box_is_not_treated_as_unbounded(), test_wide_finite_box_scaled_window_is_centered_and_inside()

### Community 527 - "data"
Cohesion: 0.18
Nodes (11): comment_char, delimiter, skip_header, sigma, x, y, data, ascii (+3 more)

### Community 528 - "sample_workflow_visualization.yaml"
Cohesion: 0.18
Nodes (10): export, format, results_file, fitting, method, p0, metadata, dataset_id (+2 more)

### Community 529 - "TestGradientCorrectness"
Cohesion: 0.18
Nodes (4): TestGradientCorrectness, exp_decay_sum(), exp_growth_sum(), linear_a()

### Community 531 - "test_trf_select_step.py"
Cohesion: 0.27
Nodes (3): _make_optimizer(), test_select_step_in_bounds_fast(), test_select_step_reflection_branch()

### Community 534 - "test_chunked_fit_fallback.py"
Cohesion: 0.25
Nodes (5): _make_fitter(), test_first_chunk_without_p0_still_uses_fit(), test_multichunk_unusable_covariance_threads_latest_fit(), test_unusable_covariance_uses_latest_fit_not_p0(), test_usable_covariance_precision_weights_kick_in()

### Community 535 - "TestChunkConvergenceAccounting"
Cohesion: 0.20
Nodes (5): _gauss(), _gauss_data(), TestChunkConvergenceAccounting, TestFullOutputRejectedOnLargePath, e()

### Community 536 - "audit-spec-2026-11-04.md"
Cohesion: 0.36
Nodes (7): GUI crash recovery and bounds preservation (findings 17, 18, 29), Exported session bundle fitted fabricated placeholder data above 20 points, CLI reference and 11 YAML workflow examples corrected, GUI data import ignored input_file and column assignments, ModelRegistry first-model candidate filtering fix, NLSQ documented-contract audit — 2026-11-04, GUI/YAML round trip lost workflow and global settings

### Community 537 - "configure_notebooks.py CLI"
Cohesion: 0.22
Nodes (10): configure_notebooks.py CLI, Notebook Configuration Utilities, Incremental processing via SHA-256 checksums (.notebook_transforms.json), IPythonDisplayImportTransformer, MatplotlibInlineTransformer, NotebookTransformer (Strategy interface), Parallel notebook processing (ProcessPoolExecutor), PltShowReplacementTransformer (+2 more)

### Community 538 - "CMAESOptimizer"
Cohesion: 0.22
Nodes (9): Global Optimization reference, BIPOPRestarter, CMAESConfig, CMAESDiagnostics, estimate_cmaes_memory_gb / auto_configure_cmaes_memory, CMA-ES population batching and data streaming, CMAESOptimizer, MethodSelector (+1 more)

### Community 539 - "Section 07 Global Optimization (Scripts README)"
Cohesion: 0.27
Nodes (10): Section 07 Global Optimization (Notebooks README), fit(workflow='auto_global') global optimization, CMAESOptimizer / CMAESConfig (requires evosax), CMA-ES presets (cmaes-fast, cmaes, cmaes-global), MethodSelector (scale_ratio > 1000 and evosax -> CMA-ES, else Multi-Start), Sampling functions (latin_hypercube_sample, sobol_sample, halton_sample, scale_samples_to_bounds), Section 07 Global Optimization (Scripts README), CMA-ES presets table (scripts) (+2 more)

### Community 542 - "NLSQ Scripts (maintenance utilities README)"
Cohesion: 0.24
Nodes (10): NLSQ_EXAMPLES_QUICK quick mode (honored by 02, 03, 04 only), NLSQ Scripts (maintenance utilities README), benchmarks/ (benchmark_baseline, benchmark_us1, benchmark_us2), check_core_install.py (wheel-only smoke test), notebooks/convert_examples.py (notebook <-> script converter), Quick-mode env vars (NLSQ_EXAMPLES_QUICK, NLSQ_EXAMPLES_MAX_SAMPLES, NLSQ_EXAMPLES_TMPDIR), quick_sitecustomize/ runtime helpers, notebooks/regenerate_notebooks.py (--banners mode) (+2 more)

### Community 543 - "02_builtin_models.yaml"
Cohesion: 0.20
Nodes (9): export, results_file, metadata, description, version, workflow_name, model, name (+1 more)

### Community 544 - "main_plot"
Cohesion: 0.20
Nodes (10): alpha, enabled, level, confidence_band, grid_alpha, show_grid, title, x_label (+2 more)

### Community 545 - "batch_workflow_1.yaml"
Cohesion: 0.20
Nodes (9): export, results_file, metadata, description, version, workflow_name, model, name (+1 more)

### Community 546 - "residuals_plot"
Cohesion: 0.20
Nodes (10): alpha, enabled, marker, show_zero_line, size, std_bands, type, enabled (+2 more)

### Community 547 - "batch_workflow_2.yaml"
Cohesion: 0.20
Nodes (9): export, results_file, metadata, description, version, workflow_name, model, name (+1 more)

### Community 548 - "residuals_plot"
Cohesion: 0.20
Nodes (10): alpha, enabled, marker, show_zero_line, size, std_bands, type, enabled (+2 more)

### Community 549 - "batch_workflow_3.yaml"
Cohesion: 0.20
Nodes (9): export, results_file, metadata, description, version, workflow_name, model, name (+1 more)

### Community 550 - "residuals_plot"
Cohesion: 0.20
Nodes (10): alpha, enabled, marker, show_zero_line, size, std_bands, type, enabled (+2 more)

### Community 554 - "check_core_install.py"
Cohesion: 0.47
Nodes (8): check_chunked(), check_curve_fit(), check_no_extras(), check_plot(), _close(), _data(), main(), _model()

### Community 556 - "data"
Cohesion: 0.20
Nodes (10): sigma, x, y, delimiter, header, data, columns, csv (+2 more)

### Community 557 - "test_review_2026_11_06_cli.py"
Cohesion: 0.38
Nodes (6): test_colliding_names_from_other_roots_still_blocked(), test_load_pickle_gadgets_rejected(), test_none_from_helper_means_no_default(), test_numeric_symbols_colliding_with_blocked_modules_allowed(), test_plain_load_calls_allowed(), _valid()

### Community 558 - "annotation"
Cohesion: 0.29
Nodes (7): enabled, fontsize, location, show_chi_squared, show_r_squared, show_rmse, annotation

### Community 560 - "exponential_csv_data"
Cohesion: 0.29
Nodes (3): exponential_csv_data(), linear_data_file(), temp_workspace()

### Community 565 - "global_optimization/test_review_2026_11_11_round8.py"
Cohesion: 0.33
Nodes (5): _Capture, _fake_start(), _run(), test_concurrent_multistart_runs_each_replay_once(), test_only_winner_warning_reaches_handler()

### Community 566 - "_std_cov"
Cohesion: 0.29
Nodes (4): _std_cov(), test_standard_and_exact_agree_when_well_conditioned(), test_standard_covariance_is_invariant_to_column_units(), test_standard_covariance_scale_back_matches_rescaled_problem()

### Community 571 - "_History"
Cohesion: 0.22
Nodes (3): _History, test_nested_fit_keeps_outer_history_drop_count(), run()

### Community 572 - "audit-complexity-2026-11-04.md"
Cohesion: 0.22
Nodes (7): GlobalOptimizationConfig to_dict/from_dict field inventory consolidation, _fit_with_streaming private bridge (retained), Makefile cleanup exclusions and parallel-target aliases, _prepare_chunked_data unused helper (removed), Native SciPy QMC (Sobol/Halton) replacement (rejected, negative-skip mismatch), Warmup L-BFGS construction and norm-clipping consolidation, Unused xxhash runtime dependency (retained per packaging design)

### Community 573 - "test_exact_prototype_bench.py"
Cohesion: 0.53
Nodes (3): test_bench_impls_agree_on_cost(), test_bench_prints_which_impl_ran(), test_bench_rejects_unknown_impl()

### Community 574 - "histogram"
Cohesion: 0.22
Nodes (9): alpha, bins, edgecolor, enabled, show_normal_fit, title, x_label, y_label (+1 more)

### Community 575 - "fitting"
Cohesion: 0.22
Nodes (9): lower, upper, fitting, bounds, ftol, gtol, max_nfev, p0 (+1 more)

### Community 576 - "nlsq.core.functions module"
Cohesion: 0.22
Nodes (9): nlsq.core.functions.exponential_decay (function API doc), nlsq.core.functions.exponential_growth (function API doc), nlsq.core.functions.gaussian (function API doc), nlsq.core.functions.linear (function API doc), nlsq.core.functions.lorentzian (function API doc), nlsq.core.functions.polynomial (function API doc), nlsq.core.functions.power_law (function API doc), nlsq.core.functions.sigmoid (function API doc) (+1 more)

### Community 577 - "nlsq.diagnostics module"
Cohesion: 0.22
Nodes (9): nlsq.diagnostics.AnalysisResult (class API doc), nlsq.diagnostics.DiagnosticLevel (class API doc), DiagnosticLevel.BASIC, DiagnosticLevel.FULL, nlsq.diagnostics.DiagnosticPlugin (class API doc), nlsq.diagnostics.DiagnosticsConfig (class API doc), nlsq.diagnostics.DiagnosticsReport (class API doc), nlsq.diagnostics.GradientHealthReport (class API doc) (+1 more)

### Community 578 - "fitting"
Cohesion: 0.22
Nodes (9): fitting, absolute_sigma, check_finite, ftol, gtol, loss, max_nfev, p0 (+1 more)

### Community 579 - "include"
Cohesion: 0.22
Nodes (9): export, format, include, results_file, convergence_info, covariance, parameters, statistics (+1 more)

### Community 584 - "Repeated codebase review, 2026-11-05"
Cohesion: 0.33
Nodes (6): Refuted candidates and review limits, Repeated codebase review, 2026-11-05, Review rounds and final verification, Scope and stopping condition, Spec and runtime findings, Standards

### Community 585 - "global_optimization/test_r4_config_validation.py"
Cohesion: 0.24
Nodes (8): _is_int(), test_cmaes_config_integral_floats_become_int(), test_cmaes_config_rejects_bad_seed(), test_cmaes_config_rejects_boolean_scalar_counts(), test_cmaes_integral_values_still_accepted(), test_cmaes_non_finite_floats_rejected(), test_cmaes_non_integral_counts_rejected(), test_with_overrides_unknown_field_raises()

### Community 586 - "test_hybrid_auto_layout.py"
Cohesion: 0.42
Nodes (5): _data(), _model(), test_auto_streaming_1d_x_unchanged(), test_auto_streaming_2d_x_matches_trf(), test_auto_streaming_2d_x_return_eval_scipy_layout()

### Community 587 - "Verification"
Cohesion: 0.25
Nodes (8): Additional correctness findings, Complexity, Interrupted-run failure inventory, JAX persistent-cache decompression warning (cause not established), NLSQ parallel audit and debugging synthesis, Spec, Standards, Verification

### Community 588 - "Streaming & Production Category Template"
Cohesion: 0.29
Nodes (8): Streaming & Production Category Template, Advanced Production Patterns (circuit breaker, bulkhead, graceful degradation), Checkpoint and Resume pattern, docs/howto/debug_bad_fits.rst, Fault Tolerance Configuration (retry, backoff), Monitoring and Observability metrics, Production Checklist (config, monitoring, reliability, performance, operations), docs/howto/streaming_checkpoints.rst

### Community 590 - "data"
Cohesion: 0.25
Nodes (8): data, dataset_id, format, input_file, npz, sigma_key, x_key, y_key

### Community 591 - "data"
Cohesion: 0.25
Nodes (8): data, dataset_id, format, hdf5, input_file, sigma_path, x_path, y_path

### Community 592 - "sample_custom_model.py"
Cohesion: 0.25
Nodes (3): bounds(), custom_linear(), estimate_p0()

### Community 595 - "_exact_pcov00"
Cohesion: 0.33
Nodes (3): _exact_pcov00(), test_exact_rank_cutoff_is_p_eps_lambda_max(), test_exact_rank_cutoff_scales_with_p()

### Community 598 - "test_review_2026_11_12_f10a_nstarts.py"
Cohesion: 0.43
Nodes (4): _data(), _f(), _ssr(), test_workflow_default_n_starts_is_ten_not_one()

### Community 606 - "NLSQ Test Suite (tests README)"
Cohesion: 0.36
Nodes (8): NLSQ Test Suite (tests README), Test writing best practices (one concept per test, Arrange-Act-Assert, fixtures), Coverage policy (80% target in pyproject.toml, coverage-by-module), Pull request test checklist, Running tests (pytest, make test/test-fast/test-cpu, -k, -m), Test categories (unit, integration, property-based Hypothesis, performance/slow), Test organization by category (core, advanced, infrastructure, robustness), Test troubleshooting (JAX CPU backend, OOM with -n 2, skip slow tests)

### Community 610 - "test_numerical_correctness.py"
Cohesion: 0.08
Nodes (5): TestGradientCorrectness, loss_fn(), TestNoisyDataRecovery, TestReproducibility, TestVmapCorrectness

### Community 616 - "Stale global inspect.signature mock after inference moved to core/problem.py"
Cohesion: 0.38
Nodes (7): Stale global inspect.signature mock after inference moved to core/problem.py, fit_plot/residuals_plot downsampling consolidation (_downsample helper), _downsample ImportError from stale long-lived workers, test_estimate_n_params_fallback legacy-test disposition, _n_params_from_signature (positional-kind parameter count), SciPy curve_fit p0 introspection contract (getfullargspec_no_self), Interrupted broad run at 87% (stale-worker failures)

### Community 617 - "09 Advanced Gallery (Notebooks README, fit() + presets)"
Cohesion: 0.29
Nodes (7): Quick Comparison (without vs with feature), Multi-Start optimization, 09 Advanced Gallery (Notebooks README, fit() + presets), curve_fit() single-start vs fit() multi-start comparison, GlobalOptimizationConfig (n_starts, sampler, center_on_p0, scale_factor), fit() presets fast/robust/global (1/5/20 multi-starts), curve_fit() vs fit() comparison (gallery)

### Community 618 - "annotation"
Cohesion: 0.29
Nodes (7): enabled, fontsize, location, show_chi_squared, show_r_squared, show_rmse, annotation

### Community 619 - "data"
Cohesion: 0.29
Nodes (7): alpha, capsize, label, marker, show_errorbars, size, data

### Community 620 - "annotation"
Cohesion: 0.29
Nodes (7): enabled, fontsize, location, show_chi_squared, show_r_squared, show_rmse, annotation

### Community 621 - "histogram"
Cohesion: 0.29
Nodes (7): alpha, bins, edgecolor, enabled, show_normal_fit, title, histogram

### Community 622 - "annotation"
Cohesion: 0.29
Nodes (7): enabled, fontsize, location, show_chi_squared, show_r_squared, show_rmse, annotation

### Community 623 - "data"
Cohesion: 0.29
Nodes (7): alpha, capsize, label, marker, show_errorbars, size, data

### Community 624 - "histogram"
Cohesion: 0.29
Nodes (7): alpha, bins, edgecolor, enabled, show_normal_fit, title, histogram

### Community 625 - "annotation"
Cohesion: 0.29
Nodes (7): enabled, fontsize, location, show_chi_squared, show_r_squared, show_rmse, annotation

### Community 626 - "data"
Cohesion: 0.29
Nodes (7): alpha, capsize, label, marker, show_errorbars, size, data

### Community 627 - "histogram"
Cohesion: 0.29
Nodes (7): alpha, bins, edgecolor, enabled, show_normal_fit, title, histogram

### Community 628 - "annotation"
Cohesion: 0.29
Nodes (7): enabled, fontsize, location, show_chi_squared, show_r_squared, show_rmse, annotation

### Community 629 - "data"
Cohesion: 0.29
Nodes (7): alpha, capsize, label, marker, show_errorbars, size, data

### Community 630 - "fitting"
Cohesion: 0.29
Nodes (7): fitting, absolute_sigma, ftol, gtol, max_nfev, method, xtol

### Community 631 - "histogram"
Cohesion: 0.29
Nodes (7): alpha, bins, edgecolor, enabled, show_normal_fit, title, histogram

### Community 632 - "annotation"
Cohesion: 0.29
Nodes (7): enabled, fontsize, location, show_chi_squared, show_r_squared, show_rmse, annotation

### Community 633 - "histogram"
Cohesion: 0.29
Nodes (7): alpha, bins, edgecolor, enabled, show_normal_fit, title, histogram

### Community 634 - "annotation"
Cohesion: 0.29
Nodes (7): enabled, fontsize, location, show_chi_squared, show_r_squared, show_rmse, annotation

### Community 635 - "histogram"
Cohesion: 0.29
Nodes (7): alpha, bins, edgecolor, enabled, show_normal_fit, title, histogram

### Community 636 - "nlsq.device module"
Cohesion: 0.29
Nodes (7): nlsq.device.check_gpu_availability (function API doc), nlsq.device.check_plugin_conflicts (function API doc), nlsq.device.get_device_info (function API doc), nlsq.device.get_gpu_info (function API doc), nlsq.device.get_recommended_package (function API doc), nlsq.device.get_system_cuda_version (function API doc), nlsq.device module

### Community 637 - "test_r22_exact_scale.py"
Cohesion: 0.47
Nodes (3): _m(), test_exact_streaming_converges_with_large_y_scale(), test_hybrid_workflow_rejects_data_mask_and_omit()

### Community 638 - "test_initial_model_failure_does_not_replay_checked_data"
Cohesion: 0.33
Nodes (3): test_factory_iterator_closed_when_probe_fails(), factory(), test_initial_model_failure_does_not_replay_checked_data()

### Community 639 - "residuals_plot"
Cohesion: 0.29
Nodes (7): enabled, show_zero_line, std_bands, type, enabled, levels, residuals_plot

### Community 640 - "_make_style"
Cohesion: 0.48
Nodes (6): _make_style(), base(), __call__(), cb(), method(), rec()

### Community 643 - "test_save_iterations_fit.py"
Cohesion: 0.43
Nodes (4): _fit(), _model(), test_fit_saves_iteration_history(), test_nothing_saved_when_unset_or_disabled()

### Community 644 - "nlsq.precision.bound_inference.infer_bounds"
Cohesion: 0.33
Nodes (6): nlsq.precision.bound_inference.analyze_bounds_quality, nlsq.precision.bound_inference.BoundsInference, nlsq.precision.bound_inference.infer_bounds_for_multistart, nlsq.precision.bound_inference.infer_bounds, nlsq.precision.bound_inference.merge_bounds, nlsq.stability.fallback.AddParameterBoundsStrategy

### Community 646 - "Gallery (Domain Examples) Category Template"
Cohesion: 0.33
Nodes (6): Gallery (Domain Examples) Category Template, Domain Background section (model equation, parameter meaning), docs/howto/optimize_performance.rst, Parameter Interpretation Guide table, Goodness-of-fit quality assessment (chi2/dof, R2, residuals), damped_oscillation.ipynb (pilot Gallery notebook)

### Community 647 - "data"
Cohesion: 0.33
Nodes (6): alpha, label, marker, show_errorbars, size, data

### Community 648 - "data"
Cohesion: 0.33
Nodes (6): alpha, label, marker, show_errorbars, size, data

### Community 649 - "annotation"
Cohesion: 0.33
Nodes (6): enabled, fontsize, location, show_r_squared, show_rmse, annotation

### Community 650 - "data"
Cohesion: 0.33
Nodes (6): alpha, capsize, marker, show_errorbars, size, data

### Community 651 - "annotation"
Cohesion: 0.33
Nodes (6): enabled, fontsize, location, show_r_squared, show_rmse, annotation

### Community 652 - "data"
Cohesion: 0.33
Nodes (6): alpha, capsize, marker, show_errorbars, size, data

### Community 653 - "annotation"
Cohesion: 0.33
Nodes (6): enabled, fontsize, location, show_r_squared, show_rmse, annotation

### Community 654 - "data"
Cohesion: 0.33
Nodes (6): alpha, capsize, marker, show_errorbars, size, data

### Community 656 - "annotation"
Cohesion: 0.33
Nodes (6): enabled, fontsize, location, show_r_squared, show_rmse, annotation

### Community 657 - "default"
Cohesion: 0.33
Nodes (6): default, confidence, data, fit, residuals, color_schemes

### Community 658 - "data"
Cohesion: 0.33
Nodes (6): alpha, color, marker, show_errorbars, size, data

### Community 663 - "test_custom_vjp_instances_do_not_share_a_bwd_rule"
Cohesion: 0.40
Nodes (5): test_custom_vjp_instances_do_not_share_a_bwd_rule(), make(), g(), run(), model()

### Community 668 - "prepare_problem"
Cohesion: 0.40
Nodes (5): nlsq.core.problem module docs, curve_fit, prepare_problem, PrepareContext, PreparedProblem

### Community 669 - "nlsq.error_messages module docs"
Cohesion: 0.50
Nodes (5): nlsq.error_messages module docs, analyze_failure, check_convergence_quality, Error categories (input validation, convergence, numerical, JAX), format_error_message

### Community 670 - "fit"
Cohesion: 0.40
Nodes (5): label, linestyle, linewidth, n_points, fit

### Community 671 - "fit"
Cohesion: 0.40
Nodes (5): label, linestyle, linewidth, n_points, fit

### Community 672 - "fitting"
Cohesion: 0.40
Nodes (5): fitting, ftol, gtol, max_nfev, xtol

### Community 673 - "fit"
Cohesion: 0.40
Nodes (5): label, linestyle, linewidth, n_points, fit

### Community 674 - "fitting"
Cohesion: 0.40
Nodes (5): fitting, ftol, gtol, max_nfev, xtol

### Community 675 - "std_bands"
Cohesion: 0.40
Nodes (5): std_bands, alpha, colors, enabled, levels

### Community 676 - "fit"
Cohesion: 0.40
Nodes (5): label, linestyle, linewidth, n_points, fit

### Community 677 - "legend"
Cohesion: 0.40
Nodes (5): enabled, fontsize, frameon, location, legend

### Community 678 - "fit"
Cohesion: 0.40
Nodes (5): label, linestyle, linewidth, n_points, fit

### Community 679 - "fit"
Cohesion: 0.40
Nodes (5): label, linestyle, linewidth, n_points, fit

### Community 680 - "fitting"
Cohesion: 0.40
Nodes (5): fitting, ftol, gtol, max_nfev, xtol

### Community 681 - "fitting"
Cohesion: 0.40
Nodes (5): fitting, ftol, gtol, max_nfev, xtol

### Community 682 - "fitting"
Cohesion: 0.40
Nodes (5): fitting, ftol, gtol, max_nfev, xtol

### Community 683 - "fitting"
Cohesion: 0.40
Nodes (5): fitting, ftol, gtol, max_nfev, xtol

### Community 692 - "Advanced User Guide"
Cohesion: 0.50
Nodes (4): Advanced User Guide, API levels: fit(), CurveFit, LeastSquares, Advanced guide toctree sections (tutorials, API reference, performance, stability, deep dives), Architecture documentation refresh (routing, exact default, fallback chain)

### Community 693 - "nlsq.callbacks.CallbackBase (autoclass page)"
Cohesion: 0.50
Nodes (4): nlsq.callbacks.CallbackBase (autoclass page), nlsq.callbacks.CallbackChain (autoclass page), nlsq.callbacks.EarlyStopping (autoclass page), nlsq.callbacks.IterationLogger (autoclass page)

### Community 694 - "JAX-specific utilities and functions"
Cohesion: 0.50
Nodes (4): nlsq.common_jax module docs, JAX-specific utilities and functions, nlsq.common_scipy module docs, SciPy compatibility layer and shared utilities

### Community 695 - "nlsq.types API doc"
Cohesion: 0.67
Nodes (4): nlsq.types API doc, Diagnostic TypedDicts (CheckpointInfo, CommonError, AggregateStats, StreamingDiagnostics), ModelFunction / JacobianFunction / CallbackFunction / LossFunction, NLSQ type aliases (ArrayLike, JAXArray, FloatArray, BoundsTuple, MethodLiteral)

### Community 697 - "legend"
Cohesion: 0.50
Nodes (4): enabled, frameon, location, legend

### Community 698 - "legend"
Cohesion: 0.50
Nodes (4): enabled, frameon, location, legend

### Community 699 - "confidence_band"
Cohesion: 0.50
Nodes (4): alpha, enabled, level, confidence_band

### Community 700 - "confidence_band"
Cohesion: 0.50
Nodes (4): alpha, enabled, level, confidence_band

### Community 701 - "confidence_band"
Cohesion: 0.50
Nodes (4): alpha, enabled, level, confidence_band

### Community 702 - "model"
Cohesion: 0.50
Nodes (4): model, auto_p0, name, type

### Community 704 - "nlsq.diagnostics.run_plugins"
Cohesion: 0.67
Nodes (3): nlsq.diagnostics.PluginRegistry, nlsq.diagnostics.PluginResult, nlsq.diagnostics.run_plugins

### Community 705 - "NumericalStabilityGuard (three modes)"
Cohesion: 0.67
Nodes (3): FallbackOrchestrator and recovery, NumericalStabilityGuard (three modes), solve_with_cholesky_fallback (Cholesky -> eigendecomposition)

### Community 706 - "API token authentication (TEST_PYPI_API_TOKEN, PYPI_API_TOKEN)"
Cohesion: 1.00
Nodes (3): API token authentication (TEST_PYPI_API_TOKEN, PYPI_API_TOKEN), PyPI Publishing Setup Guide, PyPI trusted publishing via publish.yml

### Community 707 - "NLSQ Logo"
Cohesion: 0.67
Nodes (3): Dotted curve fit motif (blue data points rising to peak, gray points decaying), NLSQ Logo, NLSQ wordmark (dark gray bold sans-serif)

### Community 708 - "nlsq.callbacks module"
Cohesion: 0.67
Nodes (3): nlsq.callbacks.ProgressBar (class API doc), nlsq.callbacks.StopOptimization (class API doc), nlsq.callbacks module

## Ambiguous Edges - Review These
- `Removed domain workflow presets mapped to core presets` → `fit() presets table (default/fast/precise/global/streaming)`  [AMBIGUOUS]
  docs/howto/migration.rst · relation: conceptually_related_to
- `fit() workflow selection (auto, auto_global, hpc)` → `fit() presets table (default/fast/precise/global/streaming)`  [AMBIGUOUS]
  docs/reference/configuration.rst · relation: conceptually_related_to
- `sample_data_with_nan.txt fixture (NaN and Inf values)` → `NLSQ Test Suite (tests README)`  [AMBIGUOUS]
  tests/README.md · relation: conceptually_related_to
- `Migration from removed presets (v0.6.3) to workflow + tolerances` → `fit() presets fast/robust/global (1/5/20 multi-starts)`  [AMBIGUOUS]
  examples/notebooks/09_gallery_advanced/README.md · relation: conceptually_related_to

## Knowledge Gaps
- **386 isolated node(s):** `Common JAX Pitfalls (traced shapes, in-place ops, Python control flow)`, `JAX Device Placement (CPU/GPU)`, `vmap Batching`, `Robust Loss Functions (soft_l1, huber, cauchy, arctan)`, `curve_fit full_output Mode` (+381 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 11653 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **189 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `curve_fit()` connect `curve_fit` to `pathlib`, `DiagnosticsConfig`, `TestEdgeCases`, `04_gallery/chemistry/titration_curves.py`, `jax_numpy`, `CMAESConfig`, `ExportPage`, `safe_dumps`, `IterationLogger`, `test_wrapper_cache.py`, `._setup_normalization`, `NumericalStabilityGuard`, `ModelHealthIssue`, `TestEdgeCases`, `test_hybrid_config.py`, `test_review_2026_11_15_stability_r1.py`, `AdaptiveHybridStreamingOptimizer`, `numpy`, `LDMemoryConfig`, `GlobalOptimizationConfig`, `test_exact_lm.py`, `FitVisualizer`, `test_core_d_review_2026_11_15.py`, `TestNoNaNInfInResults`, `test_curvefit_golden_master.py`, `TrustRegionReflective`, `core/test_f1_round2_2026_11_18.py`, `FallbackOrchestrator`, `minpack.py`, `ResultsPage`, `CurveFitResult`, `.test_scipy_compatibility_exponential_model`, `test_r25_misc.py`, `_record`, `jax`, `pytest`, `test_result.py`, `core/test_audit_standards_2026_11_04.py`, `diagnostics/test_integration.py`, `TestBackwardCompatibility`, `center_samples_around_p0`, `ParameterNormalizer`, `test_hybrid_auto_layout.py`, `LeastSquares`, `fit`, `curve_fit_large`, `TestExponentialDecay`, `common_scipy.py`, `profile_optimization`, `MemoryConfig`, `linear`, `streaming/test_review_2026_11_18_r2_f4.py`, `test_numerical_correctness.py`, `TestAnalyticalSolutions`, `MultiStartOrchestrator`, `test_core_c_review_2026_11_15.py`, `problem.py`, `test_core_batch_a_review_2026_11_15.py`, `test_algorithm_efficiency.py`, `TestFallbackIntegration`, `CurveFit`, `linear`, `os`, `transform_to_bounds`, `test_save_iterations_fit.py`, `test_review_2026_11_11_scale.py`, `trf.py`, `infer_bounds`, `SparseOptimizer`, `cost`, `trf_jit.py`, `test_correlated_prediction_interval.py`, `test_custom_vjp_instances_do_not_share_a_bwd_rule`, `test_host_device_transfers.py`, `test_masked_sigma_rows.py`, `TestTRFBasic`, `nlsq/gui_qt/__init__.py`, `estimate_initial_parameters`, `TestBugFixRegressions`, `test_review_2026_11_15_stability_r1.py`, `test_review_2026_11_16_utils_r1.py`, `test_benchmark_core.py`, `test_review_2026_11_26_b3_exact.py`, `test_bind_ignores_concurrent_writes_to_shared_instance_state`, `Exact`, `test_device_policy.py`, `TestComprehensiveCoverage`, `test_problem.py`, `OptimizeWarning`, `test_callbacks.py`, `gaussian`, `test_review_2026_11_26_b4_hybrid.py`, `test_adaptive_hybrid_round2_fixes.py`, `test_hybrid_prepare_problem.py`, `TestInitModule`, `functions.py`, `test_adaptive_hybrid_integration.py`, `warnings`, `test_f2_review_2026_11_18.py`, `test_pr63_review_followups.py`, `test_review_2026_11_04_core.py`, `TestTargetCoverage`, `test_review_2026_11_26_b7_codex.py`, `_capture_minpack_log`, `integration/test_integration.py`, `auto_select_algorithm`, `TestAdditionalCoverage`, `TestConvergenceGuarantees`, `LossFunctionsJIT`, `fallback.py`, `cmaes_optimizer.py`, `result_enhancements_demo.py`, `test_r4_validation.py`, `test_cmaes_review_2026_11_07.py`, `TestEndToEndValidation`, `TestValidatorsCoverage`, `TestDefenseLayersCurveFitIntegration`, `test_review_2026_11_18_f3_hybrid.py`, `exponential_model`, `sparse_parameter_selection_model`, `callbacks_demo.py`, `test_review_2026_11_11_callbacks_cmaes_p0.py`, `test_core_review_2026_10_29.py`, `TestValidatorIntegration`, `ProgressBar`, `test_review_2026_11_04c_chunked_fixes.py`, `test_review_2026_11_11_hybrid_round7.py`, `test_review_2026_11_18_f2_core.py`, `test_review_2026_11_26_b1_r2.py`, `TestSelectorAnalysis`, `test_r27_open_items.py`, `sigmoid`, `test_r5_fixes.py`, `test_review_2026_11_11_round5.py`, `exponential_model`, `matplotlib_pyplot`, `test_performance_regression.py`, `test_multistart_r7_fixes.py`, `TestRefactoringValidation`, `TestAlgorithmSelector`, `enhanced_error_messages_demo.py`, `09_gallery_advanced/physics/spectroscopy_peaks.py`, `polynomial`, `test_covariance_characterization.py`, `exponential_model`, `test_decomposition_performance.py`, `TestAlgorithmSelectorBasic`, `TestNumericalStabilityEdgeCases`, `unittest`, `test_r26_misc.py`, `test_hybrid_2d_x_routes.py`, `test_r10_cmaes_direct_nan_policy.py`, `04_gallery/engineering/sensor_calibration.py`, `TestNumericalEquivalence`, `TestLinearFunction`?**
  _High betweenness centrality (0.126) - this node is a cross-community bridge._
- **Are the 9 inferred relationships involving `curve_fit()` (e.g. with `.curve_fit()` and `DiagnosticLevel`) actually correct?**
  _`curve_fit()` has 9 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Common JAX Pitfalls (traced shapes, in-place ops, Python control flow)`, `JAX Device Placement (CPU/GPU)`, `vmap Batching` to the rest of the system?**
  _386 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `.register` be split into smaller, more focused modules?**
  _Cohesion score 0.015315195753151958 - nodes in this community are weakly interconnected._
- **Why does `HybridStreamingConfig` connect `HybridStreamingConfig` to `test_group_variance_bounds.py`, `PhaseOrchestrator`, `jax_numpy`, `test_r3_hybrid_window.py`, `._setup_normalization`, `test_normal_equations_characterization.py`, `curve_fit`, `._run_phase1_warmup`, `test_hybrid_config.py`, `test_covariance_characterization.py`, `MemoryBudgetSelector`, `test_review_2026_11_18_f3_hybrid.py`, `AdaptiveHybridStreamingOptimizer`, `TestBugFixRegressions`, `CheckpointManager`, `streaming/test_review_2026_11_11_round7_sec.py`, `test_large_strategy_routing.py`, `LDMemoryConfig`, `fixture`, `hybrid_config.py`, `h5py`, `large_fit.py`, `core/test_f1_round2_2026_11_18.py`, `._clip_update_norm`, `minpack.py`, `workflow.py`, `test_adaptive_hybrid_active_set_perf.py`, `Exact`, `ClusterDetector`, `pytest`, `test_large_fit_legacy_shim.py`, `OptimizeWarning`, `core/test_audit_standards_2026_11_04.py`, `test_cg_solver.py`, `adaptive_hybrid.py`, `test_review_2026_11_04b_checkpoint.py`, `test_review_2026_11_11_hybrid_round7.py`, `ParameterNormalizer`, `WarmupPhase`, `test_review_2026_11_26_b4_hybrid.py`, `GaussNewtonPhase`, `test_adaptive_hybrid_round2_fixes.py`, `test_r26_misc.py`, `test_hybrid_2d_x_routes.py`, `test_residual_group_label_validation.py`, `fit`, `test_review_2026_11_26_b1_r2.py`, `Auto`, `test_adaptive_hybrid_integration.py`, `warnings`, `test_review_2026_11_18_r2_f3_hybrid.py`, `test_review_2026_11_16_streaming_hybrid_r1.py`, `.fit`, `test_pr63_review_followups.py`, `build_large_strategy`, `large_dataset.py`, `test_r2_validation.py`, `TestMultiFeatureXdataJacobian`, `problem.py`, `._setup`, `phases/checkpoint.py`, `test_review_2026_11_11_round5.py`, `test_algorithm_efficiency.py`, `matplotlib_pyplot`, `test_r22_exact_scale.py`, `CurveFit`?**
  _High betweenness centrality (0.039) - this node is a cross-community bridge._

### Low-confidence Hints
_AMBIGUOUS edges — the extractor was unsure. Verify before acting on these._

- **What is the exact relationship between `Removed domain workflow presets mapped to core presets` and `fit() presets table (default/fast/precise/global/streaming)`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `fit() workflow selection (auto, auto_global, hpc)` and `fit() presets table (default/fast/precise/global/streaming)`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._