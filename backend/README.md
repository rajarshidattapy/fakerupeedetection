# Backend — native screening starter

This is a deliberately small, explainable parallel-computing demonstration. It reads an 8-bit grayscale PGM image, calculates basic print/edge texture signals using OpenMP, spreads an image batch across MPI ranks, and calls the CUDA feature code in `../model/` when enabled.

The score is a demo heuristic, **not** a bank-grade classifier. Replace `heuristic_score()` with a trained CNN/TensorRT inference function once model weights and a labelled, legally sourced dataset are available.

## Build

```sh
make omp
./rupee_screen note.pgm

# CUDA + MPI machine
make cuda mpi
mpirun -n 4 ./rupee_screen note1.pgm note2.pgm note3.pgm note4.pgm
```

## Why a note is flagged

The program prints the component measurements instead of only returning a label:

- low micro-text texture variance can suggest copied/blurred detail;
- anomalous edge energy can suggest ink/print irregularity;
- unusual intensity variance can suggest a paper/lighting mismatch.

These are screening hints only. A production system must include denomination-specific geometry checks, robust capture guidance, calibrated thresholds, adversarial testing, and manual escalation for uncertain results.
