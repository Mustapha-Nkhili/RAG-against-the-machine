VENV = .venv
MYPY_FLAGS = --warn-return-any --warn-unused-ignores --ignore-missing-imports \
						 --disallow-untyped-defs --check-untyped-defs
ARGS ?=

run: $(VENV)
	uv run -m src $(ARGS)

$(VENV): pyproject.toml uv.lock
	uv sync
	@touch $(VENV)


install: $(VENV)


debug: $(VENV)
	uv run python -m pdb -m src $(ARGS)


clean:
	rm -rf .mypy_cache
	rm -rf src/__pycache__


lint: $(VENV)
	uv run flake8 . --extend-exclude=$(VENV),data
	uv run mypy . $(MYPY_FLAGS)


.PHONY: run install debug lint clean
