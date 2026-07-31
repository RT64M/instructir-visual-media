# InstructIR instruction-degradation study

This repository contains the code for a local study of InstructIR (ECCV 2024).
It evaluates how restoration quality changes when a text instruction matches or
misidentifies the degradation present in an image.

The study runs the authors' public InstructIR weights on deterministic synthetic
noise, blur, low-light, and mixed-degradation conditions. It includes a
no-reference instruction selector with thresholds fitted on disjoint development
images, plus tests for the metric and detector behavior.

## Contents

- `src/`: study definition, runtime helpers, metrics, and InstructIR adapter.
- `scripts/run_study.py`: runs the InstructIR experiment.
- `tests/`: deterministic unit tests.
- `pyproject.toml` and `uv.lock`: pinned Python environment.

Generated images, model weights, report files, and experimental outputs are not
included in this repository. The run downloads the public upstream code and model
weights as needed, then writes local artifacts under `data/` and `submissions/`.

## Run

```bash
uv sync
uv run python scripts/run_study.py --study 05_instructir
```

## Test

```bash
uv run python -m pytest tests -q
```

## Sources

- Paper: https://doi.org/10.1007/978-3-031-72764-1_1
- Official implementation: https://github.com/mv-lab/InstructIR
