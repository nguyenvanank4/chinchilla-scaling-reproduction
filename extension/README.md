# Chinchilla text-generation demo

A compact Streamlit page for comparing continuations from three existing
TinyStories checkpoints. The page shows each model's validation loss, parameter
count and training-token count, then generates a continuation for the same
English prompt. It contains no charts or research background sections.

## Run

From the repository root in PowerShell:

```powershell
python -m pip install -r extension/requirements-ext.txt
$env:CUDA_VISIBLE_DEVICES = ""
python -m streamlit run extension/dashboard.py --server.headless true
```

The demo loads the existing checkpoints on CPU when generation is requested;
it does not train models. The default generation uses seed 0, temperature 0.8,
top-k 40, and up to 120 new tokens. If generation takes 20 seconds or longer,
it retries with shorter output lengths. A successful result is saved to
`extension/cache/last_generation.json` and can be restored with **Dùng kết quả
đã lưu**.

The page reads role and validation-loss data from `results/`, fitted roles from
`analysis/outputs/`, and checkpoints from `models/`. If a checkpoint is
unavailable, its card says so and the demo does not substitute a checkpoint
from another compute budget.

## Tests

Run from the repository root:

```powershell
$env:CUDA_VISIBLE_DEVICES = ""
python -m pytest tests -q
python -m unittest analysis.test_analysis analysis.test_parametric analysis.test_integration
python extension/check_demo_data.py
```
