# Model

This folder contains model-adjacent inference code.

- `cuda_features.cu` — CUDA Laplacian feature extraction used by the current screening demo.

The current project uses explainable image-quality heuristics; it does not ship trained CNN weights. When a trained counterfeit/genuine classifier is ready, keep its exported weights and inference adapter here, and replace `heuristic_score()` in `../backend/main.c` with its confidence output.
