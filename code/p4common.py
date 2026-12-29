"""p4common.py - Phase 4 entry to the Phase 3 / Phase 1 helpers (p3/p3common.py, p1/common.py, used unchanged)."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# transformers 5.x asks the Hugging Face API once per layer for optional "kernels"; that used up the request quota (429) on 12-26
os.environ.setdefault("USE_HUB_KERNELS", "NO")
NET = re.compile(r"429|Too Many Requests|rate limit|publisher trust status|ConnectionError|ConnectTimeout|ReadTimeout|50[234] Server", re.I)
HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "p3"):
    sys.path.insert(0, str(d))
from p3common import DATA, ROOT, SEED, finish, loss_decreased, make_run, seed  # noqa: E402,F401

DS = Path(os.environ.get("P4_DS", "<data_root>/Physical_AI/datasets"))


def gpu_note():
    import torch
    return f"; peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" if torch.cuda.is_available() else ""


def net_error(e):
    """True when the exception or one of its causes is a request limit or a connection problem, not a model problem"""
    while e is not None:
        if NET.search(f"{type(e).__name__}: {e}"):
            return True
        e = e.__cause__ or e.__context__
    return False


def guarded(run, notes, fn, tries=6, wait=330):
    """run fn(); a request limit or connection problem is tried again after `wait` s, any other exception becomes a
    `blocked` result with its reason (the queue continues)."""
    import gc
    import time
    import traceback
    for k in range(tries):
        try:
            return fn()
        except Exception as e:
            (run.dir / "error.txt").write_text(traceback.format_exc())
            again, msg = net_error(e) and k + 1 < tries, f"{type(e).__name__}: {str(e)[:300]}"
        if not again:
            return finish(run, "blocked", msg, notes=notes)
        print(f"network problem, try {k + 2}/{tries} in {wait} s: {msg[:120]}", flush=True)
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        time.sleep(wait)


def clean_hf(mid):
    """VLM_CLEANUP=1: delete the downloaded weights of one model from the dedicated cache (HF_HOME) after its run."""
    import shutil
    h = os.environ.get("HF_HOME", "")
    if os.environ.get("VLM_CLEANUP") and h.rstrip("/").endswith("hf_p4"):
        shutil.rmtree(Path(h) / "hub" / ("models--" + mid.replace("/", "--")), ignore_errors=True)


def need_access(mid):
    """raise with a clear reason when a gated repository is not accessible with the current login."""
    from huggingface_hub import HfApi
    info = HfApi().model_info(mid)
    if info.gated:
        try:
            HfApi().auth_check(mid)
        except Exception as e:
            if net_error(e):
                raise
            raise RuntimeError(f"gated weights {mid}: accept the terms and log in ({type(e).__name__})") from None
    return mid


__all__ = ["DATA", "DS", "ROOT", "SEED", "clean_hf", "finish", "gpu_note", "guarded", "json", "loss_decreased",
           "make_run", "need_access", "net_error", "seed", "subprocess"]
