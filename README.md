# Fake Currency Detection

## Layout

```text
index.html       # browser UI — open directly or serve locally
backend/         # C, OpenMP, and MPI batch-processing code
model/           # CUDA feature/inference code and future trained-model assets
```

## Run the real local analyzer

```powershell
python backend/server.py
```

Open `http://localhost:8000` in a browser. This serves the UI and the image-analysis API together. Add a trusted genuine-note reference image under `model/references/` to enable a real feature-match comparison.

## Run the native demo

From Linux or WSL:

```bash
cd backend
make omp
./rupee_screen note.pgm
```

See `backend/README.md` for MPI and CUDA commands.
