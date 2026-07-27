# Makefile for ARC Prize 2026 Solution
# Provides common development and deployment commands

.PHONY: help install install-unsloth test test-simple test-full clean run run-test setup-venv lint format check upload-kaggle export-kaggle-notebook push-kaggle-kernel build-drm-wheelhouse upload-drm-checkpoint upload-drm-wheelhouse push-drm-kaggle-kernel push-nvarc-qwen-global-smoke serve scaling-menu grid-nvarc-qwen-single-task-lr-lora grid-nvarc-qwen-single-task-followup grid-nvarc-qwen-single-task-inference grid-nvarc-qwen-single-task-joint grid-nvarc-architects-compare setup-colab-nvarc-sweeps

PYTHON ?= $(shell if [ -x ".venv/bin/python" ]; then echo ".venv/bin/python"; else echo "python"; fi)

# Default target
help:
	@echo "ARC Prize 2026 Solution - Available Commands:"
	@echo ""
	@echo "Setup Commands:"
	@echo "  setup-venv       Create standard Python virtual environment"
	@echo "  setup-modern     Create modern LLM environment (transformers 4.56.1+)"
	@echo "  setup-legacy     Create legacy seq2seq environment (transformers 4.26.0)"
	@echo "  setup-dual-envs  Create both modern and legacy environments"
	@echo "  install          Install Python dependencies"
	@echo "  install-unsloth  Install optional Unsloth stack without replacing torch"
	@echo ""
	@echo "Development Commands:"
	@echo "  run              Run the main solution (production mode)"
	@echo "  run-test         Run the solution in test mode (faster, limited tasks)"
	@echo "  run-modern       Run with modern LLM environment (latest features)"
	@echo "  run-legacy       Run with legacy seq2seq environment (T5/Flax stable)"
	@echo "  run-test-legacy  Run test mode with legacy environment (for Flax T5)"
	@echo "  test             Run basic import and simple tests"
	@echo "  test-simple      Run simple dataset tests only"
	@echo "  test-full        Run all available tests"
	@echo "  visualize        Generate and visualize TTT/Inference datasets"
	@echo "                   Usage: make visualize [PLOTS=N] [PORT=N]"
	@echo ""
	@echo "Code Quality Commands:"
	@echo "  lint          Run basic Python linting (pyflakes if available)"
	@echo "  format        Format code with autopep8 (if available)"
	@echo "  check         Check code syntax and imports"
	@echo ""
	@echo "Scoring Commands:"
	@echo "  score         Score a submission file manually"
	@echo "                Usage: make score SUBMISSION=path/to/submission.json"
	@echo "  serve         Start web server for scoring visualization"
	@echo "                Usage: make serve [PORT=8000]"
	@echo "  logs          View recent run logs and generate leaderboard"
	@echo "  implicit-grid Run implicit list-based grid search with reporting"
	@echo "                Usage: make implicit-grid [MAX=N] [REPEAT=N] [TITLE=\"Custom Title\"]"
	@echo "  grid-nvarc-qwen Compare NVARC notebook runner vs internal pipeline"
	@echo "                Usage: make grid-nvarc-qwen [DRY=1] [MAX=N] [REPEAT=N] [TASKS=10] [SAMPLE_SEED=42] [MAX_SEQ_LENGTH=4096] [TRAIN_AUGS=1] [EVAL_AUGS=1] [AUG_MODES=nvarc,generic] [GROUP_SIZES=all,1]"
	@echo "  grid-nvarc-qwen-decode Compare internal decode modes: beam, beam+rerank, DFS, DFS+rerank"
	@echo "                Usage: make grid-nvarc-qwen-decode [DRY=1] [MAX=N] [TASK_IDS=task_18,task_31] [TASKS=10] [GROUP_SIZES=all] [MODES=beam,beam_rerank,dfs,dfs_rerank] [RERANK_SCORE_MODES=full,generation]"
	@echo "  grid-nvarc-qwen-single-task-lr-lora Run the original single-task notebook worker with an LR/LoRA sweep"
	@echo "                Defaults to the ARC 1.5 hard cluster; override with TASK_IDS=..."
	@echo "                Usage: make grid-nvarc-qwen-single-task-lr-lora [DRY=1] [MAX=N] [LRS=8e-6,2e-5,5e-5] [LORA_PAIRS=16:32,32:64,64:128]"
	@echo "  grid-nvarc-qwen-single-task-followup Run the curated follow-up single-task sweep"
	@echo "                Includes local memory-safe r256/a32 embed+bf16 variants and nearby profiles"
	@echo "                Defaults to notebook-faithful MAX_SEQ_LENGTH=3072 for the heavy r256 profiles"
	@echo "                Usage: make grid-nvarc-qwen-single-task-followup [DRY=1] [MAX=N] [REPEAT=N] [RESUME_REPORT=test_reports/a.json,test_reports/b.json] [MAX_SEQ_LENGTH=3072]"
	@echo "  grid-nvarc-qwen-single-task-inference Run the single-task notebook inference sweep with best training pinned"
	@echo "                Sweeps dfs_min_prob, num_guesses, and notebook selection mode on the ARC 1.5 hard cluster"
	@echo "                Usage: make grid-nvarc-qwen-single-task-inference [DRY=1] [MAX=N] [REPEAT=N] [RESUME_REPORT=test_reports/a.json] [MAX_SEQ_LENGTH=3072]"
	@echo "  grid-nvarc-qwen-single-task-joint Run the narrow joint train+inference sweep on the expanded ARC 1.5 hard cluster"
	@echo "                Auto-skips exact baseline combos already covered by the earlier single-task inference sweep"
	@echo "                Usage: make grid-nvarc-qwen-single-task-joint [DRY=1] [MAX=N] [REPEAT=N] [LEARNING_RATES=5e-6,8e-6] [TRAIN_AUGS=8,4] [GRADIENT_ACCUMULATION_STEPS=1,2] [RESUME_REPORT=test_reports/a.json] [MAX_SEQ_LENGTH=3072]"
	@echo "  grid-nvarc-architects-compare Compare NVARC Qwen, ARChitects 2025, and both as an ensemble"
	@echo "                Usage: make grid-nvarc-architects-compare [DRY=1] [MAX=3] [REPEAT=N] [VARIANTS=qwen,architects,ensemble] [TASK_IDS=task_18,task_31] [SAMPLE_TASKS=1] [TASKS=20]"
	@echo "  setup-colab-nvarc-sweeps Bootstrap a Colab runtime for NVARC Qwen sweeps"
	@echo "                Usage: make setup-colab-nvarc-sweeps ARGS=\"--repo-ref main\""
	@echo "  grid-nvarc-qwen-notebook-vllm Compare notebook-global vLLM raw candidates vs NVARC rerank"
	@echo "                Usage: make grid-nvarc-qwen-notebook-vllm [DRY=1] [MAX=2] [TASKS=20] [GROUP_SIZES=all] [MODES=raw_vllm,nvarc_rerank] [RERANK_SCORE_MODES=full,generation] [RERANK_AUG_LIMIT=0] [RERANK_SCORE_BATCH=16]"
	@echo "  grid-nvarc-qwen-hard-vs-control Compare the known hard task cluster vs a deterministic control slice"
	@echo "                Usage: make grid-nvarc-qwen-hard-vs-control [DRY=1] [MAX=N] [GROUP_SIZES=all] [AUG_MODES=nvarc] [CONTROL_SEED=42]"
	@echo "  grid-codet5-nvarc Compare codet5_small standard pipeline vs NVARC notebook runner"
	@echo "                Usage: make grid-codet5-nvarc [DRY=1] [MAX=2] [REPEAT=N] [TEST=1] [TASKS=N]"
	@echo "  grid-codet5-nvarc-grouped Run codet5_small with the grouped NVARC notebook runner"
	@echo "                Usage: make grid-codet5-nvarc-grouped [DRY=1] [MAX=N] [TASKS=20] [SAMPLE_SEED=42] [TASK_IDS=task_18,task_31] [TRAIN_AUGS=8] [EVAL_AUGS=2] [GROUP_SIZES=all,1]"
	@echo ""
	@echo "Scaling Experiments:"
	@echo "  scaling-menu  Launch interactive scaling workflow menu"
	@echo ""
	@echo "Deployment Commands:"
	@echo "  upload-kaggle         Upload the private code dataset to Kaggle"
	@echo "  export-kaggle-notebook Export a notebook/kernel bundle into dist/kaggle-kernels"
	@echo "  push-kaggle-kernel    Export and push a Kaggle notebook/kernel bundle"
	@echo "  build-drm-wheelhouse  Download DRM's offline Kaggle dependency wheels"
	@echo "  upload-drm-checkpoint Upload one pretrained DRM step_* checkpoint dataset"
	@echo "  upload-drm-wheelhouse Upload the DRM offline wheelhouse dataset"
	@echo "  push-drm-kaggle-kernel Push the dedicated DRM VICReg L4x4 kernel"
	@echo "  push-nvarc-qwen-global-smoke Push the fast Kaggle smoke notebook for global vLLM env checks"
	@echo "  clean         Clean temporary files and caches"

# Setup virtual environment
setup-venv:
	@echo "Setting up Python virtual environment..."
	python3 -m venv .venv
	@echo "Virtual environment created. Activate with: source .venv/bin/activate"

# Install dependencies
install:
	@echo "Installing Python dependencies..."
	pip install -r requirements.txt
	@echo "Dependencies installed successfully"

install-unsloth:
	@echo "Installing optional Unsloth stack without changing the base torch build..."
	@if [ -f ".venv/bin/python3" ]; then \
		.venv/bin/python3 -m pip install --no-deps --upgrade peft==0.18.1 trl==0.24.0 unsloth-zoo==2026.4.2 unsloth==2026.4.2 vllm==0.10.2; \
	else \
		python3 -m pip install --no-deps --upgrade peft==0.18.1 trl==0.24.0 unsloth-zoo==2026.4.2 unsloth==2026.4.2 vllm==0.10.2; \
	fi

# Setup modern LLM environment (transformers 4.56.1+) using uv
setup-modern:
	@echo "Setting up Modern LLM environment (.venv-modern) with uv..."
	uv venv .venv-modern --python 3.12
	@echo "📦 Installing modern LLM dependencies with uv..."
	bash -c "source .venv-modern/bin/activate && uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118"
	bash -c "source .venv-modern/bin/activate && uv pip install transformers==4.56.1 datasets accelerate flash-attn"
	@echo "✅ Modern LLM environment ready for latest models"

# Setup legacy seq2seq environment (transformers 4.26.0) using uv
setup-legacy:
	@echo "Setting up Legacy Seq2Seq environment (.venv-legacy) with uv..."
	uv venv .venv-legacy --python 3.10
	@echo "📦 Installing legacy seq2seq dependencies with uv..."
	bash -c "source .venv-legacy/bin/activate && uv pip install torch==2.2.0 torchvision torchaudio"
	bash -c "source .venv-legacy/bin/activate && uv pip install 'numpy<2' transformers==4.26.0 datasets accelerate pandas tqdm matplotlib scipy scikit-learn"
	@echo "✅ Legacy Seq2Seq environment ready for T5/Flax models"

# Setup both environments
setup-dual-envs: setup-modern setup-legacy
	@echo "🎯 Dual environment setup complete!"
	@echo "  📱 Modern LLM: .venv-modern (transformers 4.56.1+)"
	@echo "  🔧 Legacy Seq2Seq: .venv-legacy (transformers 4.26.0)"
	@echo ""
	@echo "Usage:"
	@echo "  make run-modern      # Latest transformers for modern LLMs"
	@echo "  make run-legacy      # Stable transformers for T5/Flax models"
	@echo "  make run-test-legacy # Test mode with legacy environment"

# Run main solution
run:
	@echo "Running ARC Prize 2026 Solution (Production Mode)..."
	@if [ -f ".venv/bin/python3" ]; then \
		echo "Using virtual environment with compatible transformers version..."; \
		bash -c 'source .venv/bin/activate && bash scripts/run_with_preserved_env.sh run .venv/bin/python3'; \
	else \
		echo "Virtual environment not found. Using system Python..."; \
		bash scripts/run_with_preserved_env.sh run python3; \
	fi

# Run solution in test mode
run-test:
	@echo "Running ARC Prize 2026 Solution (Test Mode)..."
	@if [ -f ".venv/bin/python3" ]; then \
		echo "Using virtual environment with compatible transformers version..."; \
		bash -c 'source .venv/bin/activate && bash scripts/run_with_preserved_env.sh test .venv/bin/python3'; \
	else \
		echo "Virtual environment not found. Using system Python..."; \
		bash scripts/run_with_preserved_env.sh test python3; \
	fi

# Run with modern LLM environment (transformers 4.56.1+)
run-modern:
	@echo "Running ARC Prize 2026 Solution with MODERN LLM environment..."
	@if [ -f ".venv-modern/bin/python3" ]; then \
		echo "Using modern LLM environment (transformers 4.56.1+)..."; \
		bash -c "source .venv-modern/bin/activate && .venv-modern/bin/python3 -m src.main"; \
	else \
		echo "Modern LLM environment not found. Run: make setup-modern"; \
		exit 1; \
	fi

# Run with legacy seq2seq environment (transformers 4.26.0)
run-legacy:
	@echo "Running ARC Prize 2026 Solution with LEGACY SEQ2SEQ environment..."
	@if [ -f ".venv-legacy/bin/python3" ]; then \
		echo "Using legacy seq2seq environment (transformers 4.26.0)..."; \
		bash -c "source .venv-legacy/bin/activate && set -a && [ -f .env ] && source .env && set +a && .venv-legacy/bin/python3 -m src.main"; \
	else \
		echo "Legacy seq2seq environment not found. Run: make setup-legacy"; \
		exit 1; \
	fi

# Run test mode with legacy environment (for Flax T5 models)
run-test-legacy:
	@echo "Running ARC Prize 2026 Solution (Test Mode) with LEGACY SEQ2SEQ environment..."
	@if [ -f ".venv-legacy/bin/python3" ]; then \
		echo "Using legacy seq2seq environment for Flax T5 compatibility..."; \
		bash -c "source .venv-legacy/bin/activate && set -a && [ -f .env ] && source .env && set +a && TEST_MODE=true .venv-legacy/bin/python3 -m src.main"; \
	else \
		echo "Legacy seq2seq environment not found. Run: make setup-legacy"; \
		exit 1; \
	fi

# Basic tests
test:
	@echo "Running basic tests..."
	python3 -m src.tests.test_imports
	python3 -m src.tests.test_dataset_simple

# Simple dataset tests only
test-simple:
	@echo "Running simple dataset tests..."
	python3 -m src.tests.test_dataset_simple

# Run all tests
test-full:
	@echo "Running all available tests..."
	python3 -m src.tests.test_imports
	python3 -m src.tests.test_dataset_simple
	python3 -m src.tests.test_dataset_validation
	python3 -m src.tests.test_local_run
	python3 -m src.tests.test_run_simple
	python3 -m src.tests.test_run

# Run Ruff lint checks and length limits
lint:
	@echo "Running Ruff lint checks..."
	@command -v ruff >/dev/null 2>&1 || { echo 'Ruff not installed. Run: python3 -m pip install ruff'; exit 1; }
	ruff check --preview
	@echo "Validating function and module length limits..."
	python3 tools/lint_length_limits.py

# Format code with Ruff
format:
	@echo "Formatting code with Ruff formatter..."
	@command -v ruff >/dev/null 2>&1 || { echo 'Ruff not installed. Run: python3 -m pip install ruff'; exit 1; }
	ruff format
	@echo "Fixing imports with Ruff..."
	ruff check --select I --fix

# Check code syntax and imports
check:
	@echo "Checking code syntax and imports..."
	python3 -m py_compile src/main.py
	python3 -m py_compile src/modules/*.py
	python3 -m src.tests.test_imports

# Score a submission file manually
score:
	@if [ -z "$(SUBMISSION)" ]; then \
		echo "Usage: make score SUBMISSION=path/to/submission.json [SOLUTIONS=path/to/solutions.json] [PLOTS=N]"; \
		echo "Example: make score SUBMISSION=submission.json"; \
		echo "Example: make score SUBMISSION=submission.json SOLUTIONS=custom_solutions.json"; \
		echo "Example: make score SUBMISSION=submission.json PLOTS=20"; \
		echo "Example: make score SUBMISSION=submission.json PLOTS=all"; \
		echo ""; \
		echo "Or use the standalone script directly:"; \
		echo "  python scripts/score_submission.py submission.json"; \
		echo "  python scripts/score_submission.py submission.json --plots 5"; \
		echo "  python scripts/score_submission.py submission.json --plots all"; \
		echo "  python scripts/score_submission.py submission.json solutions.json --plots 20"; \
		echo "  python scripts/score_submission.py submission.json --no-html"; \
	else \
		$(if $(PLOTS), \
			$(if $(SOLUTIONS), python scripts/score_submission.py $(SUBMISSION) $(SOLUTIONS) --plots $(PLOTS), python scripts/score_submission.py $(SUBMISSION) --plots $(PLOTS)), \
			$(if $(SOLUTIONS), python scripts/score_submission.py $(SUBMISSION) $(SOLUTIONS), python scripts/score_submission.py $(SUBMISSION))); \
	fi

# Upload to Kaggle (requires kaggle CLI setup)
upload-kaggle:
	@if [ -f "scripts/upload_to_kaggle.py" ]; then \
		echo "Uploading to Kaggle..."; \
		$(PYTHON) scripts/upload_to_kaggle.py; \
	else \
		echo "Kaggle upload script not found. Check scripts/ directory."; \
	fi

export-kaggle-notebook:
	@if [ -f "scripts/export_kaggle_notebook.py" ]; then \
		$(PYTHON) scripts/export_kaggle_notebook.py $(ARGS); \
	else \
		echo "Kaggle notebook export script not found. Check scripts/ directory."; \
	fi

push-kaggle-kernel:
	@if [ -f "scripts/push_kaggle_kernel.py" ]; then \
		$(PYTHON) scripts/push_kaggle_kernel.py $(ARGS); \
	else \
		echo "Kaggle kernel push script not found. Check scripts/ directory."; \
	fi

push-drm-kaggle-kernel:
	@if [ -f "scripts/push_drm_kernel.py" ]; then \
		$(PYTHON) scripts/push_drm_kernel.py $(ARGS); \
	else \
		echo "DRM Kaggle push script not found. Check scripts/ directory."; \
	fi

build-drm-wheelhouse:
	$(PYTHON) scripts/build_drm_kaggle_wheelhouse.py $(ARGS)

upload-drm-checkpoint:
	$(PYTHON) scripts/upload_drm_asset_to_kaggle.py checkpoint $(ARGS)

upload-drm-wheelhouse:
	$(PYTHON) scripts/upload_drm_asset_to_kaggle.py wheelhouse $(ARGS)

push-nvarc-qwen:
	@if [ -f "scripts/push_nvarc_qwen_kernel.py" ]; then \
		python scripts/push_nvarc_qwen_kernel.py $(ARGS); \
	else \
		echo "NVARC Qwen push script not found. Check scripts/ directory."; \
	fi

push-nvarc-qwen-global-smoke:
	@if [ -f "scripts/push_nvarc_qwen_global_smoke_kernel.py" ]; then \
		python scripts/push_nvarc_qwen_global_smoke_kernel.py $(ARGS); \
	else \
		echo "NVARC Qwen global smoke push script not found. Check scripts/ directory."; \
	fi

# Clean temporary files
clean:
	@echo "Cleaning temporary files..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name "*.pyo" -delete 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/ .coverage htmlcov/ 2>/dev/null || true
	@echo "Cleanup complete"

# Development workflow shortcuts
dev-setup: setup-venv install
	@echo "Development environment setup complete!"
	@echo "Activate with: source .venv/bin/activate"

quick-test: test
	@echo "Quick test completed"

dev-check: check test
	@echo "Development checks completed"

# Dataset visualization
visualize:
	@if [ -z "$(PLOTS)" ] && [ -z "$(PORT)" ]; then \
		echo "Generating dataset visualizations with default settings..."; \
		python3 -m src.tests.test_dataset_visualization; \
	else \
		$(if $(PLOTS), \
			$(if $(PORT), python3 -m src.tests.test_dataset_visualization --plots $(PLOTS) --port $(PORT), python -m src.tests.test_dataset_visualization --plots $(PLOTS)), \
			$(if $(PORT), python3 -m src.tests.test_dataset_visualization --port $(PORT), python -m src.tests.test_dataset_visualization)); \
	fi

# Start web server for scoring visualization
serve:
	@if [ -f "scoring_visualizations/scoring_report.html" ]; then \
		PORT_NUM=$${PORT:-8000}; \
		echo "Starting web server on port $$PORT_NUM..."; \
		echo ""; \
		echo "🌐 Available Pages:"; \
		echo "  📊 Latest Run Details: http://localhost:$$PORT_NUM/scoring_report.html"; \
		echo "  🏆 Run Leaderboard:   http://localhost:$$PORT_NUM/leaderboard.html"; \
		echo ""; \
		echo "📁 Serving from: $$(pwd)/scoring_visualizations"; \
		echo "⏹️  Press Ctrl+C to stop the server"; \
		echo ""; \
		cd scoring_visualizations && python3 -m http.server $$PORT_NUM; \
	else \
		echo "Error: scoring_visualizations/scoring_report.html not found"; \
		echo ""; \
		echo "🚀 To generate scoring visualizations:"; \
		echo "  make score SUBMISSION=your_submission.json"; \
		echo "  python scripts/score_submission.py submission.json"; \
		echo ""; \
		echo "📂 Or check if the file exists in a different location:"; \
		echo "  ls -la scoring_visualizations/"; \
		echo "  ls -la /kaggle/working/scoring_visualizations/ 2>/dev/null || true"; \
	fi

# View run logs and generate leaderboard
logs:
	@echo "📋 Recent Run Logs:"
	@echo ""
	@if [ -d "run_logs" ]; then \
		ls -la run_logs/*.json 2>/dev/null | head -10 || echo "No run logs found in run_logs/"; \
	elif [ -d "/kaggle/working/run_logs" ]; then \
		ls -la /kaggle/working/run_logs/*.json 2>/dev/null | head -10 || echo "No run logs found in /kaggle/working/run_logs/"; \
	else \
		echo "No run logs directory found. Run the solution first to generate logs."; \
	fi
	@echo ""
	@echo "🏆 To view the run leaderboard:"
	@echo "  1. Generate scoring visualizations: make score SUBMISSION=submission.json"
	@echo "  2. Start web server: make serve"
	@echo "  3. Open: http://localhost:8000/leaderboard.html"

# Run implicit grid search (list-based MODEL_SETTINGS sweep)
implicit-grid:
	@if echo "$(MAKECMDGOALS)" | grep -E '\b(REPEAT|MAX|TITLE|RUN_TITLE)\b' >/dev/null; then \
		echo "❌ Detected bare 'REPEAT', 'MAX', 'TITLE', or 'RUN_TITLE'. Use assignment syntax (e.g. make implicit-grid REPEAT=4 MAX=10 TITLE=\"My Experiment\" RUN_TITLE=\"Sweep {combo_id}\")"; \
		exit 2; \
	fi
	@echo "Running implicit grid search (list-based parameters)..."
	@echo "Use MAX to limit combinations, REPEAT to repeat each, TITLE for custom report names, and RUN_TITLE for per-run titles"
	@echo "Example: make implicit-grid MAX=10 REPEAT=3 TITLE=\"Tokenizer Dropout Experiment\" RUN_TITLE=\"LoRA Sweep {combo_id}\""
	@if [ -f ".venv/bin/python3" ]; then \
		echo "Using virtual environment with compatible transformers version..."; \
		bash -c 'saved_model_config_modules="$(MODEL_CONFIG_MODULES)"; saved_model_paths="$(MODEL_PATHS)"; saved_giotto_path="$(GIOTTO_LONGT5_MODEL_PATH)"; saved_giotto_path_alt="$(GIOTTO_MODEL_PATH)"; saved_giotto_legacy_path="$(GIOTTI_LONGT5_MODEL_PATH)"; saved_giotto_legacy_path_alt="$(GIOTTI_MODEL_PATH)"; saved_arc_data_path="$(ARC_DATA_PATH)"; saved_data_path="$(DATA_PATH)"; source .venv/bin/activate && set -a && [ -f .env ] && source .env && set +a && [ -n "$$saved_model_config_modules" ] && export MODEL_CONFIG_MODULES="$$saved_model_config_modules"; [ -n "$$saved_model_paths" ] && export MODEL_PATHS="$$saved_model_paths"; [ -n "$$saved_arc_data_path" ] && export ARC_DATA_PATH="$$saved_arc_data_path"; [ -n "$$saved_data_path" ] && export DATA_PATH="$$saved_data_path"; giotto_path="$$saved_giotto_path"; [ -z "$$giotto_path" ] && giotto_path="$$saved_giotto_legacy_path"; giotto_path_alt="$$saved_giotto_path_alt"; [ -z "$$giotto_path_alt" ] && giotto_path_alt="$$saved_giotto_legacy_path_alt"; [ -n "$$giotto_path" ] && export GIOTTO_LONGT5_MODEL_PATH="$$giotto_path"; [ -n "$$giotto_path_alt" ] && export GIOTTO_MODEL_PATH="$$giotto_path_alt"; .venv/bin/python3 -m src.main_implicit_grid_search --report-prefix implicit_grid_search_report $(if $(MAX),--max-combinations $(MAX),) $(if $(REPEAT),--repeat $(REPEAT),) $(if $(TITLE),--title "$(TITLE)",) $(if $(RUN_TITLE),--run-title "$(RUN_TITLE)",)'; \
	else \
		echo "Virtual environment not found. Using system Python..."; \
		bash -c 'saved_model_config_modules="$(MODEL_CONFIG_MODULES)"; saved_model_paths="$(MODEL_PATHS)"; saved_giotto_path="$(GIOTTO_LONGT5_MODEL_PATH)"; saved_giotto_path_alt="$(GIOTTO_MODEL_PATH)"; saved_giotto_legacy_path="$(GIOTTI_LONGT5_MODEL_PATH)"; saved_giotto_legacy_path_alt="$(GIOTTI_MODEL_PATH)"; saved_arc_data_path="$(ARC_DATA_PATH)"; saved_data_path="$(DATA_PATH)"; set -a && [ -f .env ] && source .env && set +a && [ -n "$$saved_model_config_modules" ] && export MODEL_CONFIG_MODULES="$$saved_model_config_modules"; [ -n "$$saved_model_paths" ] && export MODEL_PATHS="$$saved_model_paths"; [ -n "$$saved_arc_data_path" ] && export ARC_DATA_PATH="$$saved_arc_data_path"; [ -n "$$saved_data_path" ] && export DATA_PATH="$$saved_data_path"; giotto_path="$$saved_giotto_path"; [ -z "$$giotto_path" ] && giotto_path="$$saved_giotto_legacy_path"; giotto_path_alt="$$saved_giotto_path_alt"; [ -z "$$giotto_path_alt" ] && giotto_path_alt="$$saved_giotto_legacy_path_alt"; [ -n "$$giotto_path" ] && export GIOTTO_LONGT5_MODEL_PATH="$$giotto_path"; [ -n "$$giotto_path_alt" ] && export GIOTTO_MODEL_PATH="$$giotto_path_alt"; python3 -m src.main_implicit_grid_search --report-prefix implicit_grid_search_report $(if $(MAX),--max-combinations $(MAX),) $(if $(REPEAT),--repeat $(REPEAT),) $(if $(TITLE),--title "$(TITLE)",) $(if $(RUN_TITLE),--run-title "$(RUN_TITLE)",)'; \
	fi

grid-nvarc-qwen:
	@echo "Running NVARC Qwen grid search..."
	@if [ -f ".venv/bin/python3" ]; then \
		echo "Using virtual environment with compatible transformers version..."; \
		bash scripts/run_with_preserved_env.sh test .venv/bin/python3 scripts/nvarc_qwen_grid_search.py \
			$(if $(DRY),--dry-run,) \
			$(if $(MAX),--max-combinations $(MAX),) \
			$(if $(REPEAT),--repeat $(REPEAT),) \
			$(if $(TITLE),--title "$(TITLE)",) \
			$(if $(REPORT_PREFIX),--report-prefix "$(REPORT_PREFIX)",) \
			$(if $(RUN_TITLE),--run-title "$(RUN_TITLE)",) \
			$(if $(TASK_IDS),--task-ids "$(TASK_IDS)",) \
			$(if $(TASKS),--num-tasks $(TASKS),) \
			$(if $(SAMPLE_SEED),--sample-seed $(SAMPLE_SEED),) \
			$(if $(MAX_SEQ_LENGTH),--max-seq-length $(MAX_SEQ_LENGTH),) \
			$(if $(TTT_ITEMS),--ttt-items $(TTT_ITEMS),) \
			$(if $(INF_ITEMS),--inference-items $(INF_ITEMS),) \
			$(if $(TRAIN_AUGS),--train-augs "$(TRAIN_AUGS)",) \
			$(if $(EVAL_AUGS),--eval-augs "$(EVAL_AUGS)",) \
			$(if $(DFS),--dfs-min-prob "$(DFS)",) \
			$(if $(AUG_MODES),--internal-aug-modes "$(AUG_MODES)",) \
			$(if $(GROUP_SIZES),--group-sizes "$(GROUP_SIZES)",) \
			$(if $(RERANK),--rerank-candidates "$(RERANK)",); \
	else \
		echo "Virtual environment not found. Using system Python..."; \
		bash scripts/run_with_preserved_env.sh test python3 scripts/nvarc_qwen_grid_search.py \
			$(if $(DRY),--dry-run,) \
			$(if $(MAX),--max-combinations $(MAX),) \
			$(if $(REPEAT),--repeat $(REPEAT),) \
			$(if $(TITLE),--title "$(TITLE)",) \
			$(if $(REPORT_PREFIX),--report-prefix "$(REPORT_PREFIX)",) \
			$(if $(RUN_TITLE),--run-title "$(RUN_TITLE)",) \
			$(if $(TASK_IDS),--task-ids "$(TASK_IDS)",) \
			$(if $(TASKS),--num-tasks $(TASKS),) \
			$(if $(SAMPLE_SEED),--sample-seed $(SAMPLE_SEED),) \
			$(if $(MAX_SEQ_LENGTH),--max-seq-length $(MAX_SEQ_LENGTH),) \
			$(if $(TTT_ITEMS),--ttt-items $(TTT_ITEMS),) \
			$(if $(INF_ITEMS),--inference-items $(INF_ITEMS),) \
			$(if $(TRAIN_AUGS),--train-augs "$(TRAIN_AUGS)",) \
			$(if $(EVAL_AUGS),--eval-augs "$(EVAL_AUGS)",) \
			$(if $(DFS),--dfs-min-prob "$(DFS)",) \
			$(if $(AUG_MODES),--internal-aug-modes "$(AUG_MODES)",) \
			$(if $(GROUP_SIZES),--group-sizes "$(GROUP_SIZES)",) \
			$(if $(RERANK),--rerank-candidates "$(RERANK)",); \
	fi

grid-nvarc-architects-compare:
	@echo "Running NVARC Qwen vs ARChitects 2025 model comparison..."
	@if [ -f ".venv/bin/python3" ]; then \
		echo "Using virtual environment with compatible transformers version..."; \
		bash scripts/run_with_preserved_env.sh $(if $(FULL),run,test) .venv/bin/python3 scripts/nvarc_architects_model_compare_grid_search.py \
			$(if $(DRY),--dry-run,) \
			$(if $(MAX),--max-combinations $(MAX),) \
			$(if $(REPEAT),--repeat $(REPEAT),) \
			$(if $(TITLE),--title "$(TITLE)",) \
			$(if $(REPORT_PREFIX),--report-prefix "$(REPORT_PREFIX)",) \
			$(if $(RUN_TITLE),--run-title "$(RUN_TITLE)",) \
			$(if $(VARIANTS),--variants "$(VARIANTS)",) \
			$(if $(TASK_IDS),--task-ids "$(TASK_IDS)",) \
			$(if $(SAMPLE_TASKS),--sample-tasks,) \
			$(if $(TASKS),--num-tasks $(TASKS),) \
			$(if $(SAMPLE_SEED),--sample-seed $(SAMPLE_SEED),) \
			$(if $(TTT_ITEMS),--ttt-items $(TTT_ITEMS),) \
			$(if $(INF_ITEMS),--inference-items $(INF_ITEMS),) \
			$(if $(NVARC_TRAIN_AUGS),--nvarc-train-augs $(NVARC_TRAIN_AUGS),) \
			$(if $(NVARC_EVAL_AUGS),--nvarc-eval-augs $(NVARC_EVAL_AUGS),) \
			$(if $(ARCHITECTS_TRAIN_AUGS),--architects-train-augs $(ARCHITECTS_TRAIN_AUGS),) \
			$(if $(ARCHITECTS_INFER_AUGS),--architects-infer-augs $(ARCHITECTS_INFER_AUGS),) \
			$(if $(ARCHITECTS_MIN_PROB),--architects-min-prob $(ARCHITECTS_MIN_PROB),) \
			$(if $(QWEN_MAX_SEQ_LENGTH),--qwen-max-seq-length $(QWEN_MAX_SEQ_LENGTH),) \
			$(if $(ARCHITECTS_MAX_SEQ_LENGTH),--architects-max-seq-length $(ARCHITECTS_MAX_SEQ_LENGTH),) \
			$(if $(FULL),--full-run,); \
	else \
		echo "Virtual environment not found. Using system Python..."; \
		bash scripts/run_with_preserved_env.sh $(if $(FULL),run,test) python3 scripts/nvarc_architects_model_compare_grid_search.py \
			$(if $(DRY),--dry-run,) \
			$(if $(MAX),--max-combinations $(MAX),) \
			$(if $(REPEAT),--repeat $(REPEAT),) \
			$(if $(TITLE),--title "$(TITLE)",) \
			$(if $(REPORT_PREFIX),--report-prefix "$(REPORT_PREFIX)",) \
			$(if $(RUN_TITLE),--run-title "$(RUN_TITLE)",) \
			$(if $(VARIANTS),--variants "$(VARIANTS)",) \
			$(if $(TASK_IDS),--task-ids "$(TASK_IDS)",) \
			$(if $(SAMPLE_TASKS),--sample-tasks,) \
			$(if $(TASKS),--num-tasks $(TASKS),) \
			$(if $(SAMPLE_SEED),--sample-seed $(SAMPLE_SEED),) \
			$(if $(TTT_ITEMS),--ttt-items $(TTT_ITEMS),) \
			$(if $(INF_ITEMS),--inference-items $(INF_ITEMS),) \
			$(if $(NVARC_TRAIN_AUGS),--nvarc-train-augs $(NVARC_TRAIN_AUGS),) \
			$(if $(NVARC_EVAL_AUGS),--nvarc-eval-augs $(NVARC_EVAL_AUGS),) \
			$(if $(ARCHITECTS_TRAIN_AUGS),--architects-train-augs $(ARCHITECTS_TRAIN_AUGS),) \
			$(if $(ARCHITECTS_INFER_AUGS),--architects-infer-augs $(ARCHITECTS_INFER_AUGS),) \
			$(if $(ARCHITECTS_MIN_PROB),--architects-min-prob $(ARCHITECTS_MIN_PROB),) \
			$(if $(QWEN_MAX_SEQ_LENGTH),--qwen-max-seq-length $(QWEN_MAX_SEQ_LENGTH),) \
			$(if $(ARCHITECTS_MAX_SEQ_LENGTH),--architects-max-seq-length $(ARCHITECTS_MAX_SEQ_LENGTH),) \
			$(if $(FULL),--full-run,); \
	fi

grid-nvarc-qwen-decode:
	@echo "Running NVARC Qwen internal decode-mode grid search..."
	@if [ -f ".venv/bin/python3" ]; then \
		echo "Using virtual environment with compatible transformers version..."; \
		bash scripts/run_with_preserved_env.sh test .venv/bin/python3 scripts/nvarc_qwen_decode_grid_search.py \
			$(if $(DRY),--dry-run,) \
			$(if $(MAX),--max-combinations $(MAX),) \
			$(if $(REPEAT),--repeat $(REPEAT),) \
			$(if $(TITLE),--title "$(TITLE)",) \
			$(if $(REPORT_PREFIX),--report-prefix "$(REPORT_PREFIX)",) \
			$(if $(RUN_TITLE),--run-title "$(RUN_TITLE)",) \
			$(if $(TASK_IDS),--task-ids "$(TASK_IDS)",) \
			$(if $(TASKS),--num-tasks $(TASKS),) \
			$(if $(SAMPLE_SEED),--sample-seed $(SAMPLE_SEED),) \
			$(if $(MAX_SEQ_LENGTH),--max-seq-length $(MAX_SEQ_LENGTH),) \
			$(if $(TTT_ITEMS),--ttt-items $(TTT_ITEMS),) \
			$(if $(INF_ITEMS),--inference-items $(INF_ITEMS),) \
			$(if $(TRAIN_AUGS),--train-augs $(TRAIN_AUGS),) \
			$(if $(EVAL_AUGS),--eval-augs $(EVAL_AUGS),) \
			$(if $(GROUP_SIZES),--group-sizes "$(GROUP_SIZES)",) \
			$(if $(MODES),--decode-modes "$(MODES)",) \
			$(if $(BEAM_SIZE),--beam-size $(BEAM_SIZE),) \
			$(if $(RETURN_SEQS),--return-sequences $(RETURN_SEQS),) \
			$(if $(RERANK),--rerank-candidates $(RERANK),) \
			$(if $(RERANK_SCORE_MODES),--rerank-score-modes "$(RERANK_SCORE_MODES)",) \
			$(if $(DFS),--dfs-min-prob $(DFS),); \
	else \
		echo "Virtual environment not found. Using system Python..."; \
		bash scripts/run_with_preserved_env.sh test python3 scripts/nvarc_qwen_decode_grid_search.py \
			$(if $(DRY),--dry-run,) \
			$(if $(MAX),--max-combinations $(MAX),) \
			$(if $(REPEAT),--repeat $(REPEAT),) \
			$(if $(TITLE),--title "$(TITLE)",) \
			$(if $(REPORT_PREFIX),--report-prefix "$(REPORT_PREFIX)",) \
			$(if $(RUN_TITLE),--run-title "$(RUN_TITLE)",) \
			$(if $(TASK_IDS),--task-ids "$(TASK_IDS)",) \
			$(if $(TASKS),--num-tasks $(TASKS),) \
			$(if $(SAMPLE_SEED),--sample-seed $(SAMPLE_SEED),) \
			$(if $(MAX_SEQ_LENGTH),--max-seq-length $(MAX_SEQ_LENGTH),) \
			$(if $(TTT_ITEMS),--ttt-items $(TTT_ITEMS),) \
			$(if $(INF_ITEMS),--inference-items $(INF_ITEMS),) \
			$(if $(TRAIN_AUGS),--train-augs $(TRAIN_AUGS),) \
			$(if $(EVAL_AUGS),--eval-augs $(EVAL_AUGS),) \
			$(if $(GROUP_SIZES),--group-sizes "$(GROUP_SIZES)",) \
			$(if $(MODES),--decode-modes "$(MODES)",) \
			$(if $(BEAM_SIZE),--beam-size $(BEAM_SIZE),) \
			$(if $(RETURN_SEQS),--return-sequences $(RETURN_SEQS),) \
			$(if $(RERANK),--rerank-candidates $(RERANK),) \
			$(if $(RERANK_SCORE_MODES),--rerank-score-modes "$(RERANK_SCORE_MODES)",) \
			$(if $(DFS),--dfs-min-prob $(DFS),); \
	fi

grid-nvarc-qwen-single-task-lr-lora:
	@echo "Running NVARC Qwen legacy single-task LR/LoRA grid search..."
	@if [ -f ".venv/bin/python3" ]; then \
		echo "Using virtual environment with compatible transformers version..."; \
		bash scripts/run_with_preserved_env.sh test .venv/bin/python3 scripts/nvarc_qwen_single_task_lr_lora_grid_search.py \
			$(if $(DRY),--dry-run,) \
			$(if $(MAX),--max-combinations $(MAX),) \
			$(if $(REPEAT),--repeat $(REPEAT),) \
			$(if $(TITLE),--title "$(TITLE)",) \
			$(if $(REPORT_PREFIX),--report-prefix "$(REPORT_PREFIX)",) \
			$(if $(RUN_TITLE),--run-title "$(RUN_TITLE)",) \
			$(if $(TASK_IDS),--task-ids "$(TASK_IDS)",) \
			$(if $(TASKS),--num-tasks $(TASKS),) \
			$(if $(SAMPLE_SEED),--sample-seed $(SAMPLE_SEED),) \
			$(if $(MAX_SEQ_LENGTH),--max-seq-length $(MAX_SEQ_LENGTH),) \
			$(if $(TTT_ITEMS),--ttt-items $(TTT_ITEMS),) \
			$(if $(INF_ITEMS),--inference-items $(INF_ITEMS),) \
			$(if $(TRAIN_AUGS),--train-augs $(TRAIN_AUGS),) \
			$(if $(EVAL_AUGS),--eval-augs $(EVAL_AUGS),) \
			$(if $(LRS),--learning-rates "$(LRS)",) \
			$(if $(LORA_PAIRS),--lora-pairs "$(LORA_PAIRS)",) \
			$(if $(REPORTS_DIR),--reports-dir "$(REPORTS_DIR)",) \
			$(if $(ALLOW_REPEATS),--allow-repeats,); \
	else \
		echo "Virtual environment not found. Using system Python..."; \
		bash scripts/run_with_preserved_env.sh test python3 scripts/nvarc_qwen_single_task_lr_lora_grid_search.py \
			$(if $(DRY),--dry-run,) \
			$(if $(MAX),--max-combinations $(MAX),) \
			$(if $(REPEAT),--repeat $(REPEAT),) \
			$(if $(TITLE),--title "$(TITLE)",) \
			$(if $(REPORT_PREFIX),--report-prefix "$(REPORT_PREFIX)",) \
			$(if $(RUN_TITLE),--run-title "$(RUN_TITLE)",) \
			$(if $(TASK_IDS),--task-ids "$(TASK_IDS)",) \
			$(if $(TASKS),--num-tasks $(TASKS),) \
			$(if $(SAMPLE_SEED),--sample-seed $(SAMPLE_SEED),) \
			$(if $(MAX_SEQ_LENGTH),--max-seq-length $(MAX_SEQ_LENGTH),) \
			$(if $(TTT_ITEMS),--ttt-items $(TTT_ITEMS),) \
			$(if $(INF_ITEMS),--inference-items $(INF_ITEMS),) \
			$(if $(TRAIN_AUGS),--train-augs $(TRAIN_AUGS),) \
			$(if $(EVAL_AUGS),--eval-augs $(EVAL_AUGS),) \
			$(if $(LRS),--learning-rates "$(LRS)",) \
			$(if $(LORA_PAIRS),--lora-pairs "$(LORA_PAIRS)",) \
			$(if $(REPORTS_DIR),--reports-dir "$(REPORTS_DIR)",) \
			$(if $(ALLOW_REPEATS),--allow-repeats,); \
	fi

grid-nvarc-qwen-single-task-followup:
		@echo "Running NVARC Qwen follow-up single-task profile search..."
		@if [ -f ".venv/bin/python3" ]; then \
			echo "Using virtual environment with compatible transformers version..."; \
			bash scripts/run_with_preserved_env.sh test .venv/bin/python3 scripts/nvarc_qwen_single_task_followup_grid_search.py \
			$(if $(DRY),--dry-run,) \
			$(if $(MAX),--max-combinations $(MAX),) \
			$(if $(REPEAT),--repeat $(REPEAT),) \
			$(if $(TITLE),--title "$(TITLE)",) \
			$(if $(REPORT_PREFIX),--report-prefix "$(REPORT_PREFIX)",) \
			$(if $(RUN_TITLE),--run-title "$(RUN_TITLE)",) \
			$(if $(TASK_IDS),--task-ids "$(TASK_IDS)",) \
			$(if $(TASKS),--num-tasks $(TASKS),) \
			$(if $(SAMPLE_SEED),--sample-seed $(SAMPLE_SEED),) \
			$(if $(MAX_SEQ_LENGTH),--max-seq-length $(MAX_SEQ_LENGTH),) \
			$(if $(TTT_ITEMS),--ttt-items $(TTT_ITEMS),) \
				$(if $(INF_ITEMS),--inference-items $(INF_ITEMS),) \
				$(if $(TRAIN_AUGS),--train-augs $(TRAIN_AUGS),) \
				$(if $(EVAL_AUGS),--eval-augs $(EVAL_AUGS),) \
				$(if $(RESUME_REPORT),--resume-report "$(RESUME_REPORT)",) \
				$(if $(REPORTS_DIR),--reports-dir "$(REPORTS_DIR)",) \
				$(if $(ALLOW_REPEATS),--allow-repeats,); \
		else \
			echo "Virtual environment not found. Using system Python..."; \
			bash scripts/run_with_preserved_env.sh test python3 scripts/nvarc_qwen_single_task_followup_grid_search.py \
			$(if $(DRY),--dry-run,) \
			$(if $(MAX),--max-combinations $(MAX),) \
			$(if $(REPEAT),--repeat $(REPEAT),) \
			$(if $(TITLE),--title "$(TITLE)",) \
			$(if $(REPORT_PREFIX),--report-prefix "$(REPORT_PREFIX)",) \
			$(if $(RUN_TITLE),--run-title "$(RUN_TITLE)",) \
			$(if $(TASK_IDS),--task-ids "$(TASK_IDS)",) \
			$(if $(TASKS),--num-tasks $(TASKS),) \
			$(if $(SAMPLE_SEED),--sample-seed $(SAMPLE_SEED),) \
			$(if $(MAX_SEQ_LENGTH),--max-seq-length $(MAX_SEQ_LENGTH),) \
			$(if $(TTT_ITEMS),--ttt-items $(TTT_ITEMS),) \
				$(if $(INF_ITEMS),--inference-items $(INF_ITEMS),) \
				$(if $(TRAIN_AUGS),--train-augs $(TRAIN_AUGS),) \
				$(if $(EVAL_AUGS),--eval-augs $(EVAL_AUGS),) \
				$(if $(RESUME_REPORT),--resume-report "$(RESUME_REPORT)",) \
				$(if $(REPORTS_DIR),--reports-dir "$(REPORTS_DIR)",) \
				$(if $(ALLOW_REPEATS),--allow-repeats,); \
		fi

grid-nvarc-qwen-single-task-inference:
	@echo "Running NVARC Qwen single-task inference sweep..."
	@if [ -f ".venv/bin/python3" ]; then \
		echo "Using virtual environment with compatible transformers version..."; \
		bash scripts/run_with_preserved_env.sh test .venv/bin/python3 scripts/nvarc_qwen_single_task_inference_grid_search.py \
			$(if $(DRY),--dry-run,) \
			$(if $(MAX),--max-combinations $(MAX),) \
			$(if $(REPEAT),--repeat $(REPEAT),) \
			$(if $(TITLE),--title "$(TITLE)",) \
			$(if $(REPORT_PREFIX),--report-prefix "$(REPORT_PREFIX)",) \
			$(if $(RUN_TITLE),--run-title "$(RUN_TITLE)",) \
			$(if $(TASK_IDS),--task-ids "$(TASK_IDS)",) \
			$(if $(TASKS),--num-tasks $(TASKS),) \
			$(if $(SAMPLE_SEED),--sample-seed $(SAMPLE_SEED),) \
			$(if $(MAX_SEQ_LENGTH),--max-seq-length $(MAX_SEQ_LENGTH),) \
			$(if $(TTT_ITEMS),--ttt-items $(TTT_ITEMS),) \
			$(if $(INF_ITEMS),--inference-items $(INF_ITEMS),) \
			$(if $(TRAIN_AUGS),--train-augs $(TRAIN_AUGS),) \
			$(if $(EVAL_AUGS),--eval-augs $(EVAL_AUGS),) \
			$(if $(RESUME_REPORT),--resume-report "$(RESUME_REPORT)",) \
			$(if $(REPORTS_DIR),--reports-dir "$(REPORTS_DIR)",) \
			$(if $(ALLOW_REPEATS),--allow-repeats,); \
	else \
		echo "Virtual environment not found. Using system Python..."; \
		bash scripts/run_with_preserved_env.sh test python3 scripts/nvarc_qwen_single_task_inference_grid_search.py \
			$(if $(DRY),--dry-run,) \
			$(if $(MAX),--max-combinations $(MAX),) \
			$(if $(REPEAT),--repeat $(REPEAT),) \
			$(if $(TITLE),--title "$(TITLE)",) \
			$(if $(REPORT_PREFIX),--report-prefix "$(REPORT_PREFIX)",) \
			$(if $(RUN_TITLE),--run-title "$(RUN_TITLE)",) \
			$(if $(TASK_IDS),--task-ids "$(TASK_IDS)",) \
			$(if $(TASKS),--num-tasks $(TASKS),) \
			$(if $(SAMPLE_SEED),--sample-seed $(SAMPLE_SEED),) \
			$(if $(MAX_SEQ_LENGTH),--max-seq-length $(MAX_SEQ_LENGTH),) \
			$(if $(TTT_ITEMS),--ttt-items $(TTT_ITEMS),) \
			$(if $(INF_ITEMS),--inference-items $(INF_ITEMS),) \
			$(if $(TRAIN_AUGS),--train-augs $(TRAIN_AUGS),) \
			$(if $(EVAL_AUGS),--eval-augs $(EVAL_AUGS),) \
			$(if $(RESUME_REPORT),--resume-report "$(RESUME_REPORT)",) \
			$(if $(REPORTS_DIR),--reports-dir "$(REPORTS_DIR)",) \
			$(if $(ALLOW_REPEATS),--allow-repeats,); \
	fi

grid-nvarc-qwen-single-task-joint:
	@echo "Running NVARC Qwen single-task joint train+inference sweep..."
	@if [ -f ".venv/bin/python3" ]; then \
		echo "Using virtual environment with compatible transformers version..."; \
		bash scripts/run_with_preserved_env.sh test .venv/bin/python3 scripts/nvarc_qwen_single_task_joint_grid_search.py \
			$(if $(DRY),--dry-run,) \
			$(if $(MAX),--max-combinations $(MAX),) \
			$(if $(REPEAT),--repeat $(REPEAT),) \
			$(if $(TITLE),--title "$(TITLE)",) \
			$(if $(REPORT_PREFIX),--report-prefix "$(REPORT_PREFIX)",) \
			$(if $(RUN_TITLE),--run-title "$(RUN_TITLE)",) \
			$(if $(TASK_IDS),--task-ids "$(TASK_IDS)",) \
			$(if $(TASKS),--num-tasks $(TASKS),) \
			$(if $(SAMPLE_SEED),--sample-seed $(SAMPLE_SEED),) \
			$(if $(MAX_SEQ_LENGTH),--max-seq-length $(MAX_SEQ_LENGTH),) \
			$(if $(TTT_ITEMS),--ttt-items $(TTT_ITEMS),) \
			$(if $(INF_ITEMS),--inference-items $(INF_ITEMS),) \
			$(if $(LEARNING_RATES),--learning-rates "$(LEARNING_RATES)",) \
			$(if $(TRAIN_AUGS),--train-augs $(TRAIN_AUGS),) \
			$(if $(GRADIENT_ACCUMULATION_STEPS),--gradient-accumulation-steps "$(GRADIENT_ACCUMULATION_STEPS)",) \
			$(if $(EVAL_AUGS),--eval-augs $(EVAL_AUGS),) \
			$(if $(RESUME_REPORT),--resume-report "$(RESUME_REPORT)",) \
			$(if $(REPORTS_DIR),--reports-dir "$(REPORTS_DIR)",) \
			$(if $(ALLOW_REPEATS),--allow-repeats,); \
	else \
		echo "Virtual environment not found. Using system Python..."; \
		bash scripts/run_with_preserved_env.sh test python3 scripts/nvarc_qwen_single_task_joint_grid_search.py \
			$(if $(DRY),--dry-run,) \
			$(if $(MAX),--max-combinations $(MAX),) \
			$(if $(REPEAT),--repeat $(REPEAT),) \
			$(if $(TITLE),--title "$(TITLE)",) \
			$(if $(REPORT_PREFIX),--report-prefix "$(REPORT_PREFIX)",) \
			$(if $(RUN_TITLE),--run-title "$(RUN_TITLE)",) \
			$(if $(TASK_IDS),--task-ids "$(TASK_IDS)",) \
			$(if $(TASKS),--num-tasks $(TASKS),) \
			$(if $(SAMPLE_SEED),--sample-seed $(SAMPLE_SEED),) \
			$(if $(MAX_SEQ_LENGTH),--max-seq-length $(MAX_SEQ_LENGTH),) \
			$(if $(TTT_ITEMS),--ttt-items $(TTT_ITEMS),) \
			$(if $(INF_ITEMS),--inference-items $(INF_ITEMS),) \
			$(if $(LEARNING_RATES),--learning-rates "$(LEARNING_RATES)",) \
			$(if $(TRAIN_AUGS),--train-augs $(TRAIN_AUGS),) \
			$(if $(GRADIENT_ACCUMULATION_STEPS),--gradient-accumulation-steps "$(GRADIENT_ACCUMULATION_STEPS)",) \
			$(if $(EVAL_AUGS),--eval-augs $(EVAL_AUGS),) \
			$(if $(RESUME_REPORT),--resume-report "$(RESUME_REPORT)",) \
			$(if $(REPORTS_DIR),--reports-dir "$(REPORTS_DIR)",) \
			$(if $(ALLOW_REPEATS),--allow-repeats,); \
	fi

setup-colab-nvarc-sweeps:
	@echo "Bootstrapping Colab runtime for NVARC sweeps..."
	@python3 scripts/setup_colab_nvarc_sweeps.py $(ARGS)

grid-nvarc-qwen-notebook-vllm:
	@echo "Running NVARC Qwen notebook-global vLLM grid search..."
	@if [ -f ".venv/bin/python3" ]; then \
		echo "Using virtual environment with compatible transformers version..."; \
		bash scripts/run_with_preserved_env.sh test .venv/bin/python3 scripts/nvarc_qwen_notebook_vllm_grid_search.py \
			$(if $(DRY),--dry-run,) \
			$(if $(MAX),--max-combinations $(MAX),) \
			$(if $(REPEAT),--repeat $(REPEAT),) \
			$(if $(TITLE),--title "$(TITLE)",) \
			$(if $(REPORT_PREFIX),--report-prefix "$(REPORT_PREFIX)",) \
			$(if $(RUN_TITLE),--run-title "$(RUN_TITLE)",) \
			$(if $(TASK_IDS),--task-ids "$(TASK_IDS)",) \
			$(if $(TASKS),--num-tasks $(TASKS),) \
			$(if $(SAMPLE_SEED),--sample-seed $(SAMPLE_SEED),) \
			$(if $(MAX_SEQ_LENGTH),--max-seq-length $(MAX_SEQ_LENGTH),) \
			$(if $(TTT_ITEMS),--ttt-items $(TTT_ITEMS),) \
			$(if $(INF_ITEMS),--inference-items $(INF_ITEMS),) \
			$(if $(TRAIN_AUGS),--train-augs $(TRAIN_AUGS),) \
			$(if $(EVAL_AUGS),--eval-augs $(EVAL_AUGS),) \
			$(if $(GROUP_SIZES),--group-sizes "$(GROUP_SIZES)",) \
			$(if $(MODES),--modes "$(MODES)",) \
			$(if $(NUM_GUESSES),--num-guesses $(NUM_GUESSES),) \
			$(if $(RERANK),--rerank-candidates $(RERANK),) \
			$(if $(RERANK_AUG_LIMIT),--rerank-aug-limit $(RERANK_AUG_LIMIT),) \
			$(if $(RERANK_SCORE_MODES),--rerank-score-modes "$(RERANK_SCORE_MODES)",) \
			$(if $(RERANK_SCORE_BATCH),--rerank-score-batch-size $(RERANK_SCORE_BATCH),); \
	else \
		echo "Virtual environment not found. Using system Python..."; \
		bash scripts/run_with_preserved_env.sh test python3 scripts/nvarc_qwen_notebook_vllm_grid_search.py \
			$(if $(DRY),--dry-run,) \
			$(if $(MAX),--max-combinations $(MAX),) \
			$(if $(REPEAT),--repeat $(REPEAT),) \
			$(if $(TITLE),--title "$(TITLE)",) \
			$(if $(REPORT_PREFIX),--report-prefix "$(REPORT_PREFIX)",) \
			$(if $(RUN_TITLE),--run-title "$(RUN_TITLE)",) \
			$(if $(TASK_IDS),--task-ids "$(TASK_IDS)",) \
			$(if $(TASKS),--num-tasks $(TASKS),) \
			$(if $(SAMPLE_SEED),--sample-seed $(SAMPLE_SEED),) \
			$(if $(MAX_SEQ_LENGTH),--max-seq-length $(MAX_SEQ_LENGTH),) \
			$(if $(TTT_ITEMS),--ttt-items $(TTT_ITEMS),) \
			$(if $(INF_ITEMS),--inference-items $(INF_ITEMS),) \
			$(if $(TRAIN_AUGS),--train-augs $(TRAIN_AUGS),) \
			$(if $(EVAL_AUGS),--eval-augs $(EVAL_AUGS),) \
			$(if $(GROUP_SIZES),--group-sizes "$(GROUP_SIZES)",) \
			$(if $(MODES),--modes "$(MODES)",) \
			$(if $(NUM_GUESSES),--num-guesses $(NUM_GUESSES),) \
			$(if $(RERANK),--rerank-candidates $(RERANK),) \
			$(if $(RERANK_AUG_LIMIT),--rerank-aug-limit $(RERANK_AUG_LIMIT),) \
			$(if $(RERANK_SCORE_MODES),--rerank-score-modes "$(RERANK_SCORE_MODES)",) \
			$(if $(RERANK_SCORE_BATCH),--rerank-score-batch-size $(RERANK_SCORE_BATCH),); \
	fi

grid-nvarc-qwen-hard-vs-control:
	@echo "Running NVARC Qwen hard-vs-control comparison..."
	@if [ -f ".venv/bin/python3" ]; then \
		echo "Using virtual environment with compatible transformers version..."; \
		bash scripts/run_with_preserved_env.sh test .venv/bin/python3 scripts/nvarc_qwen_hard_vs_control.py \
			$(if $(DRY),--dry-run,) \
			$(if $(REPORT_PREFIX_BASE),--report-prefix-base "$(REPORT_PREFIX_BASE)",) \
			$(if $(TITLE),--title-base "$(TITLE)",) \
			$(if $(TASK_IDS),--hard-task-ids "$(TASK_IDS)",) \
			$(if $(TASKS),--sampled-universe-size $(TASKS),) \
			$(if $(SAMPLE_SEED),--sample-seed $(SAMPLE_SEED),) \
			$(if $(CONTROL_SEED),--control-seed $(CONTROL_SEED),) \
			$(if $(CONTROL_SIZE),--control-size $(CONTROL_SIZE),) \
			$(if $(MAX),--max-combinations $(MAX),) \
			$(if $(REPEAT),--repeat $(REPEAT),) \
			$(if $(MAX_SEQ_LENGTH),--max-seq-length $(MAX_SEQ_LENGTH),) \
			$(if $(TTT_ITEMS),--ttt-items $(TTT_ITEMS),) \
			$(if $(INF_ITEMS),--inference-items $(INF_ITEMS),) \
			$(if $(TRAIN_AUGS),--train-augs "$(TRAIN_AUGS)",) \
			$(if $(EVAL_AUGS),--eval-augs "$(EVAL_AUGS)",) \
			$(if $(DFS),--dfs-min-prob "$(DFS)",) \
			$(if $(AUG_MODES),--internal-aug-modes "$(AUG_MODES)",) \
			$(if $(GROUP_SIZES),--group-sizes "$(GROUP_SIZES)",) \
			$(if $(RERANK),--rerank-candidates "$(RERANK)",); \
	else \
		echo "Virtual environment not found. Using system Python..."; \
		bash scripts/run_with_preserved_env.sh test python3 scripts/nvarc_qwen_hard_vs_control.py \
			$(if $(DRY),--dry-run,) \
			$(if $(REPORT_PREFIX_BASE),--report-prefix-base "$(REPORT_PREFIX_BASE)",) \
			$(if $(TITLE),--title-base "$(TITLE)",) \
			$(if $(TASK_IDS),--hard-task-ids "$(TASK_IDS)",) \
			$(if $(TASKS),--sampled-universe-size $(TASKS),) \
			$(if $(SAMPLE_SEED),--sample-seed $(SAMPLE_SEED),) \
			$(if $(CONTROL_SEED),--control-seed $(CONTROL_SEED),) \
			$(if $(CONTROL_SIZE),--control-size $(CONTROL_SIZE),) \
			$(if $(MAX),--max-combinations $(MAX),) \
			$(if $(REPEAT),--repeat $(REPEAT),) \
			$(if $(MAX_SEQ_LENGTH),--max-seq-length $(MAX_SEQ_LENGTH),) \
			$(if $(TTT_ITEMS),--ttt-items $(TTT_ITEMS),) \
			$(if $(INF_ITEMS),--inference-items $(INF_ITEMS),) \
			$(if $(TRAIN_AUGS),--train-augs "$(TRAIN_AUGS)",) \
			$(if $(EVAL_AUGS),--eval-augs "$(EVAL_AUGS)",) \
			$(if $(DFS),--dfs-min-prob "$(DFS)",) \
			$(if $(AUG_MODES),--internal-aug-modes "$(AUG_MODES)",) \
			$(if $(GROUP_SIZES),--group-sizes "$(GROUP_SIZES)",) \
			$(if $(RERANK),--rerank-candidates "$(RERANK)",); \
	fi

grid-codet5-nvarc:
	@echo "Running CodeT5 Small standard-vs-NVARC grid search..."
	@PYTHONPATH=. bash -c 'set -a && [ -f .env ] && source .env && set +a; [ -n "$(TASKS)" ] && export TEST_MODE_NUM_TASKS=$(TASKS) || true; [ -n "$(TEST)" ] && export TEST_MODE=true || true; python3 scripts/codet5_nvarc_grid_search.py $(if $(DRY),--dry-run,) $(if $(MAX),--max-combinations $(MAX),) $(if $(REPEAT),--repeat $(REPEAT),)'

grid-codet5-nvarc-grouped:
	@echo "Running CodeT5 Small grouped NVARC notebook grid search..."
	@PYTHONPATH=. bash -c 'set -a && [ -f .env ] && source .env && set +a; python3 scripts/codet5_nvarc_grouped_grid_search.py $(if $(DRY),--dry-run,) $(if $(MAX),--max-combinations $(MAX),) $(if $(REPEAT),--repeat $(REPEAT),) $(if $(TASKS),--num-tasks $(TASKS),) $(if $(SAMPLE_SEED),--sample-seed $(SAMPLE_SEED),) $(if $(TASK_IDS),--task-ids "$(TASK_IDS)",) $(if $(TRAIN_AUGS),--train-augs "$(TRAIN_AUGS)",) $(if $(EVAL_AUGS),--eval-augs "$(EVAL_AUGS)",) $(if $(GROUP_SIZES),--group-sizes "$(GROUP_SIZES)",)'

# Scaling experiment menu entry point
scaling-menu:
	@echo "Launching scaling experiment menu..."
	@if [ -f ".venv/bin/python3" ]; then \
		echo "Using project virtual environment..."; \
		bash -c "source .venv/bin/activate && .venv/bin/python3 -m tools.scaling_manager menu"; \
	else \
		echo "Virtual environment not found. Using system Python..."; \
		python3 -m tools.scaling_manager menu; \
	fi
