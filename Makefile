# Makefile for ARC Prize 2026 Solution
# Provides common development and deployment commands

.PHONY: help install test test-simple test-full clean run run-test setup-venv lint format check upload-kaggle export-kaggle-notebook push-kaggle-kernel serve scaling-menu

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
	@echo ""
	@echo "Scaling Experiments:"
	@echo "  scaling-menu  Launch interactive scaling workflow menu"
	@echo ""
	@echo "Deployment Commands:"
	@echo "  upload-kaggle         Upload the private code dataset to Kaggle"
	@echo "  export-kaggle-notebook Export a notebook/kernel bundle into dist/kaggle-kernels"
	@echo "  push-kaggle-kernel    Export and push a Kaggle notebook/kernel bundle"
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
		bash -c "source .venv/bin/activate && set -a && [ -f .env ] && source .env && set +a && .venv/bin/python3 -m src.main"; \
	else \
		echo "Virtual environment not found. Using system Python..."; \
		bash -c "set -a && [ -f .env ] && source .env && set +a && python3 -m src.main"; \
	fi

# Run solution in test mode
run-test:
	@echo "Running ARC Prize 2026 Solution (Test Mode)..."
	@if [ -f ".venv/bin/python3" ]; then \
		echo "Using virtual environment with compatible transformers version..."; \
		bash -c "source .venv/bin/activate && set -a && [ -f .env ] && source .env && set +a && TEST_MODE=true .venv/bin/python3 -m src.main"; \
	else \
		echo "Virtual environment not found. Using system Python..."; \
		bash -c "set -a && [ -f .env ] && source .env && set +a && TEST_MODE=true python3 -m src.main"; \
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
		python scripts/upload_to_kaggle.py; \
	else \
		echo "Kaggle upload script not found. Check scripts/ directory."; \
	fi

export-kaggle-notebook:
	@if [ -f "scripts/export_kaggle_notebook.py" ]; then \
		python scripts/export_kaggle_notebook.py $(ARGS); \
	else \
		echo "Kaggle notebook export script not found. Check scripts/ directory."; \
	fi

push-kaggle-kernel:
	@if [ -f "scripts/push_kaggle_kernel.py" ]; then \
		python scripts/push_kaggle_kernel.py $(ARGS); \
	else \
		echo "Kaggle kernel push script not found. Check scripts/ directory."; \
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
		bash -c "source .venv/bin/activate && set -a && [ -f .env ] && source .env && set +a && .venv/bin/python3 -m src.main_implicit_grid_search --report-prefix implicit_grid_search_report $(if $(MAX),--max-combinations $(MAX),) $(if $(REPEAT),--repeat $(REPEAT),) $(if $(TITLE),--title \"$(TITLE)\",) $(if $(RUN_TITLE),--run-title \"$(RUN_TITLE)\",)"; \
	else \
		echo "Virtual environment not found. Using system Python..."; \
		bash -c "set -a && [ -f .env ] && source .env && set +a && python3 -m src.main_implicit_grid_search --report-prefix implicit_grid_search_report $(if $(MAX),--max-combinations $(MAX),) $(if $(REPEAT),--repeat $(REPEAT),) $(if $(TITLE),--title \"$(TITLE)\",) $(if $(RUN_TITLE),--run-title \"$(RUN_TITLE)\",)"; \
	fi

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
