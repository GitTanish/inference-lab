# Standalone labs

These scripts are for when you want to change the experiment, not just run a
command. Each one is self-contained and heavily commented.

| Lab | What you build or measure | Model needed? |
|---|---|---|
| `01_http_streaming.py` | Talk to llama-server with raw HTTP + SSE, measure TTFT | yes |
| `02_sampling.py` | Reshape a toy distribution with temperature, top-k, top-p, min-p | no |
| `03_kv_cache.py` | Simulate paged allocation and compute LFM3's KV budget | model file for real numbers |
| `04_attention.py` | Implement scaled dot-product attention and a KV cache in NumPy | no |
| `05_quantization.py` | Read the GGUF quant mix and calculate memory trade-offs | yes |
| `06_benchmark.py` | Read or run a benchmark, then analyze the metrics | yes for `--run` |

Run them from the project root:

```powershell
.venv\Scripts\python labs\01_http_streaming.py
.venv\Scripts\python labs\02_sampling.py
.venv\Scripts\python labs\03_kv_cache.py
.venv\Scripts\python labs\04_attention.py
.venv\Scripts\python labs\05_quantization.py
.venv\Scripts\python labs\06_benchmark.py
```

The labs import `inference_lab`, so make sure you installed the project in
editable mode:

```powershell
uv pip install -e ".[dev]"
```

## How to use a lab

1. Read the docstring and the first screen of code.
2. Run it once without changes.
3. Change one constant or function.
4. Predict what will happen.
5. Run it again.
6. Write down the difference.

If a lab starts a server, it uses a free local port and stops the server when
the script exits. Pass `--base-url` to reuse an already-running `ilab serve`.
