"""Environment readiness check — run on a fresh box (JupyterHub) before the drift run.

    python -m scripts.check_env

Verifies, with a clear ✓/✗ per line: python, torch + CUDA (the GPU is the point),
required deps, the engine imports cleanly, the drift corpus is present and parseable,
and the MiniLM encoder actually loads. Prints a final VERDICT + the next command.
"""
import sys
import os
import importlib

ok = True
cuda_ok = False


def check(name, fn, hard=True):
    """Run a check; print ✓/✗. hard=False -> failure warns but doesn't fail the verdict."""
    global ok
    try:
        print(f"  ✓ {name}: {fn()}")
        return True
    except Exception as e:
        if hard:
            ok = False
        print(f"  {'✗' if hard else '⚠'} {name}: {type(e).__name__}: {e}")
        return False


print("=== BitConsensus environment check ===")
print(f"  python: {sys.version.split()[0]}  ({sys.executable})")


def _torch():
    global cuda_ok
    import torch
    cuda_ok = torch.cuda.is_available()
    if cuda_ok:
        return f"torch {torch.__version__} | CUDA=True | {torch.cuda.get_device_name(0)}"
    return f"torch {torch.__version__} | CUDA=False  ⚠ NO GPU visible — wrong kernel/profile or CPU-only torch"
check("torch / CUDA", _torch)

print("  --- dependencies ---")
for dep in ["sentence_transformers", "faiss", "pytrec_eval", "numpy", "transformers", "sklearn"]:
    check(f"import {dep}", lambda d=dep: getattr(importlib.import_module(d), "__version__", "ok"))

print("  --- engine (src/) ---")
def _engine():
    import src.config, src.manager, src.encoder            # noqa: F401
    import src.utils.live_ingestion, src.utils.maintenance_func      # noqa: F401
    import src.utils.warm_up_func, src.utils.NBC_health_func         # noqa: F401
    from src.config import device
    return f"imports clean | src.config.device = {device}"
check("engine imports", _engine)

print("  --- drift data (dataset/cqadupstack) ---")
def _data():
    from scripts.beir_data import load_beir
    parts = []
    for s in ["android", "english", "gaming"]:
        c, _, q, _, qr = load_beir(f"dataset/cqadupstack/{s}")
        parts.append(f"{s}={len(c)}c/{len(q)}q")
    return " ".join(parts)
check("cqa corpus present + parseable", _data)

print("  --- encoder (downloads ~90MB MiniLM first run) ---")
def _encoder():
    os.environ.setdefault("HF_HUB_OFFLINE", "0")
    from src.encoder import HVEncoder
    enc = HVEncoder()
    v = enc.model.encode(["readiness probe"], convert_to_tensor=True, show_progress_bar=False)
    return f"MiniLM loaded, dense dim={v.shape[-1]}"
check("encoder loads", _encoder)

print()
if ok and cuda_ok:
    print("VERDICT: ✅ READY (GPU live) — proceed to encode:")
    print("  for sub in android english gaming; do \\")
    print("    python -m scripts.encode_corpus dataset/cqadupstack/$sub --chunk 1500; \\")
    print("    python -m scripts.encode_corpus dataset/cqadupstack/$sub --merge; done")
elif ok and not cuda_ok:
    print("VERDICT: ⚠ FUNCTIONAL but NO GPU — the drift build will run on CPU (slow).")
    print("  Fix CUDA first (GPU kernel/profile, or reinstall the CUDA torch build), then re-check.")
else:
    print("VERDICT: ❌ NOT READY — fix the ✗ lines above, then re-run this check.")
    print("  (deps -> pip install -r requirements.txt   |   no cqa data -> re-fetch with the MTEB curl block)")
sys.exit(0 if (ok and cuda_ok) else 1)
