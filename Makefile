# Makefile for ARC Prize 2025 Solution
# Provides common development and deployment commands

.PHONY: help install test test-simple test-full clean run run-test setup-venv lint format check upload-kaggle serve

# Default target
help:
	@echo "ARC Prize 2025 Solution - Available Commands:"
	@echo ""
	@echo "Setup Commands:"
	@echo "  setup-venv    Create and setup Python virtual environment"
	@echo "  install       Install Python dependencies"
	@echo ""
	@echo "Development Commands:"
	@echo "  run           Run the main solution (production mode)"
	@echo "  run-test      Run the solution in test mode (faster, limited tasks)"
	@echo "  test          Run basic import and simple tests"
	@echo "  test-simple   Run simple dataset tests only"
	@echo "  test-full     Run all available tests"
	@echo "  visualize     Generate and visualize TTT/Inference datasets"
	@echo "                Usage: make visualize [PLOTS=N] [PORT=N]"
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
	@echo ""
	@echo "Deployment Commands:"
	@echo "  upload-kaggle Upload solution to Kaggle (requires setup)"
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

# Run main solution
run:
	@echo "Running ARC Prize 2025 Solution (Production Mode)..."
	@if [ -f ".venv/bin/python3" ]; then \
		echo "Using virtual environment with compatible transformers version..."; \
		bash -c "source .venv/bin/activate && .venv/bin/python3 -m src.main"; \
	else \
		echo "Virtual environment not found. Using system Python..."; \
		python3 -m src.main; \
	fi

# Run solution in test mode
run-test:
	@echo "Running ARC Prize 2025 Solution (Test Mode)..."
	@if [ -f ".venv/bin/python3" ]; then \
		echo "Using virtual environment with compatible transformers version..."; \
		bash -c "source .venv/bin/activate && set -a && [ -f .env ] && source .env && set +a && TEST_MODE=true .venv/bin/python3 -m src.main"; \
	else \
		echo "Virtual environment not found. Using system Python..."; \
		bash -c "set -a && [ -f .env ] && source .env && set +a && TEST_MODE=true python3 -m src.main"; \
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

# Basic linting (if pyflakes is available)
lint:
	@echo "Running basic code checks..."
	@if command -v pyflakes >/dev/null 2>&1; then \
		echo "Running pyflakes..."; \
		pyflakes src/; \
	else \
		echo "pyflakes not available, running basic syntax check..."; \
		python3 -m py_compile src/main.py; \
		python3 -m py_compile src/modules/*.py; \
	fi

# Format code (if autopep8 is available)
format:
	@if command -v autopep8 >/dev/null 2>&1; then \
		echo "Formatting code with autopep8..."; \
		autopep8 --in-place --recursive src/; \
	else \
		echo "autopep8 not available. Install with: pip install autopep8"; \
	fi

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
	@echo "Running implicit grid search (list-based parameters)..."
	python3 -m src.main_implicit_grid_search --report-prefix implicit_grid_search_report $(if $(MAX),--max-combinations $(MAX),)