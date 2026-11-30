# Rupee Vision Lab — Fake Currency Detection

Streamlit UI for local image-integrity screening and genuine-reference
comparison. The existing OpenCV analysis core remains in `backend/server.py`.

## Run locally

```sh
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Add trusted genuine-note images under `model/references/` to enable reference
comparisons. The included references are loaded automatically.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. In Streamlit Community Cloud, choose **Create app**.
3. Select the repository and branch, and set **Main file path** to
   `streamlit_app.py`.
4. Deploy.

No secrets, external API, database, or second service are required. Streamlit
Cloud installs the root `requirements.txt` automatically. The app performs
analysis in memory and does not save uploaded images.

## Project layout

```text
streamlit_app.py       # Streamlit UI and deployment entry point
backend/server.py      # existing OpenCV analysis core
backend/               # C, OpenMP, and MPI batch-processing code
model/                 # CUDA code and genuine-note reference assets
.streamlit/config.toml # Streamlit theme and server configuration
requirements.txt       # Streamlit Cloud Python dependencies
```

## Run the native demo

From Linux or WSL:

```sh
cd backend
make omp
./rupee_screen note.pgm
```

See `backend/README.md` for MPI and CUDA commands.
