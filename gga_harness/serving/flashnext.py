"""Launch Qwen3.8-Flash-Next (Intel W4A16 AutoRound, 125B MoE / ~6B active) with its MTP drafter on the
Pennyroyal SGLang fork, offline, on the competition's single RTX PRO 6000 (96 GB).

This is the public serving stack of Daniel Franzen's ARC-AGI-3 milestone-2 solution (built on Tufa Labs'
Duck harness), as re-used by the public GGA notebooks (nihilisticneuralnet "GGA: QwenFN agent",
ozertuu "GGA Agent 0.429+", Apache-2.0).  Only sizing differs: GGA plays ONE game at a time, so the server
needs two concurrent requests (actor + coach) and a 64K context instead of ~100 long sessions.
No weights are trained or modified: public checkpoints only.

Kaggle inputs to attach:
  * the competition data (Generalist Gaming Agent)
  * dataset  dfranzen/pennyroyal-v253                         (offline wheelhouse, cp312)
  * model    dfranzen/intel-qwen3.8-flash-next-w4a16-autoround
  * model    dfranzen/albucino-qwen3-8-flash-next-drafter      (optional, ~2-3x faster decoding)
  * optional: the output of ozertuu/gga-sglang-cache-builder (sgl-intel-prebuilt.tar*) for a faster start
"""
from __future__ import annotations

import contextlib
import copy
import glob
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

INPUT = Path("/kaggle/input")
PREFIX = "/tmp/sgl-intel"
VENV = f"{PREFIX}/venv"
PYTHON = f"{VENV}/bin/python"
SGLANG = f"{VENV}/bin/sglang"
PORT = 8001
SERVED_NAME = "flashnext"
URL = f"http://127.0.0.1:{PORT}"
LOG = "/kaggle/working/serve.log"

CFG = dict(
    CTX=64 * 1024,          # coach conversation trims at ~44K tokens
    MEMFRAC=0.94,
    MAXREQ=2,               # actor + coach; 4 (and CUDAGRAPH_MAXBS=4) also ran fine and is needed with scouts
    CUDAGRAPH_MAXBS=2,
    MAMBA_CACHE=16,
    CHUNK=8192,
    MAX_PREFILL=16384,
    FRSPEC=True,
    AUTOTUNE=True,
    PREFETCH_CHECKPOINTS=True,
    DROP_CACHE_AFTER_LOAD=True,
    LINEAR_BACKEND="flashinfer",
    KVDTYPE="fp8_e4m3",
    SSM_DTYPE="bfloat16",
    MAMBA_RADIX="extra_buffer",
    GDN_MTP_CACHE_MODE="none",
    SPEC_STEPS=3,
    PRECACHE_DRAFT=True,
)
TOKEN_MAP_SHA = "becfa41d394b86c26c632bea8f3c6ea64bbb76d7b238d8673c06afae21269f25"
TOKENIZER_SHA = "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"
EXPERT_TARGET = r"re:^mtp\.layers\.0\.mlp\.experts\.[0-9]+\.(gate_proj|up_proj|down_proj)$"
DENSE_IGNORE = r"re:^(?!mtp\.layers\.0\.mlp\.experts(?:\.|$)).*"


def log(*a) -> None:
    print("[serve]", *a, flush=True)


def run(cmd, *, check=True, env=None):
    cmd = list(map(str, cmd))
    log("$", shlex.join(cmd)[:400])
    r = subprocess.run(cmd, text=True, capture_output=True, env=env)
    if r.stdout.strip():
        print(r.stdout.strip()[-4000:])
    if r.returncode and r.stderr.strip():
        print(r.stderr.strip()[-4000:])
    if check and r.returncode:
        raise RuntimeError(f"command failed ({r.returncode}): {shlex.join(cmd)[:300]}")
    return r


# ---------------------------------------------------------------------------------------------
# locating inputs
# ---------------------------------------------------------------------------------------------
def find_dir(preferred: str | None, *patterns: str):
    if preferred and Path(preferred).is_dir():
        return Path(preferred)
    for pat in patterns:
        hits = sorted({p.parent for p in INPUT.rglob(pat)})
        if hits:
            return hits[0]
    return None


def find_inputs() -> dict:
    wheel = find_dir("/kaggle/input/datasets/dfranzen/pennyroyal-v253")
    if wheel is None:
        wheel = next((p for p in sorted(INPUT.glob("**/*pennyroyal*"))
                      if p.is_dir() and any(p.rglob("requirements.lock"))), None)
    model = find_dir("/kaggle/input/models/dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/transformers/default/1",
                     "*flash-next-w4a16*/**/model.safetensors.index.json")
    draft = find_dir("/kaggle/input/models/dfranzen/albucino-qwen3-8-flash-next-drafter/transformers/default/1",
                     "*flash-next-drafter*/**/model.safetensors.index.json")
    return {"wheelhouse": wheel, "model": model, "draft": draft}


def find_unique(root, name, *, directory=False, required=True):
    root = Path(root)
    direct = root if root.name == name else root / name
    ok = (lambda p: p.is_dir()) if directory else (lambda p: p.is_file())
    if ok(direct):
        return direct
    hits = sorted(p for p in root.rglob(name) if ok(p))
    if len(hits) > 1:
        raise RuntimeError(f"multiple {name} under {root}: {hits}")
    if hits:
        return hits[0]
    if required:
        raise FileNotFoundError(f"{name} not found under {root}")
    return None


def sha256(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def indexed_shards(root):
    root = Path(root)
    index = json.loads((root / "model.safetensors.index.json").read_text())
    names = sorted(set(index["weight_map"].values()))
    for name in names:
        p = root / name
        if ".." in Path(name).parts or not p.is_file() or p.stat().st_size < 8:
            raise RuntimeError(f"missing or invalid shard: {p}")
    return index, names


def precache(*paths, threads: int = 16, chunk_mb: int = 32) -> None:
    """Read files once so the page cache is warm when the server loads them (Kaggle inputs are network disks).

    Parallel over 32 MB chunks rather than over files: one stream per file is what makes a 38-shard checkpoint
    load at 20-40 s per shard; many concurrent range reads saturate the mount instead."""
    t0 = time.time()
    files = []
    for p in paths:
        p = Path(p)
        files += [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
    chunk = chunk_mb << 20
    jobs = [(f, off) for f in files for off in range(0, max(1, f.stat().st_size), chunk)]
    total = sum(f.stat().st_size for f in files)
    local = threading.local()

    def read(job):
        f, off = job
        buf = getattr(local, "buf", None)
        if buf is None:
            buf = local.buf = bytearray(chunk)
        with contextlib.suppress(Exception), open(f, "rb", buffering=0) as fh:
            fh.seek(off)
            fh.readinto(buf)
    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(read, jobs))
    dt = time.time() - t0
    log(f"precached {len(files)} files ({total / 1e9:.1f} GB) in {dt:.0f}s ({total / 1e6 / max(dt, 1e-3):.0f} MB/s)")


# ---------------------------------------------------------------------------------------------
# Python 3.12 for the cp312 wheelhouse
# ---------------------------------------------------------------------------------------------
def _py_version(exe):
    try:
        out = subprocess.run([exe, "-c", "import sys, sysconfig, os; print(sys.version_info[0], sys.version_info[1], "
                              "int(os.path.isfile(os.path.join(sysconfig.get_paths()['include'], 'Python.h'))))"],
                             text=True, capture_output=True, timeout=30).stdout.split()
        return int(out[0]), int(out[1]), bool(int(out[2]))
    except Exception:
        return None


def _usable312(exe) -> bool:
    v = _py_version(exe) if exe and os.path.isfile(exe) else None
    return v is not None and v[:2] == (3, 12) and v[2]


def find_python312() -> str:
    cands = [shutil.which("python3.12"), "/usr/bin/python3.12", "/usr/local/bin/python3.12", "/opt/conda/bin/python3.12",
             *sorted(glob.glob("/opt/conda/envs/*/bin/python3.12")),
             *sorted(glob.glob("/root/.local/share/uv/python/cpython-3.12*/bin/python3.12")),
             "/tmp/py312/python/bin/python3.12"]
    for exe in cands:
        if _usable312(exe):
            return exe
    dest = Path("/tmp/py312")
    tars = sorted(INPUT.rglob("cpython-3.12*x86_64*linux-gnu*.tar.gz"))
    dirs = sorted(p.parents[1] for p in INPUT.rglob("python3.12")
                  if p.parent.name == "bin" and (p.parents[1] / "include").is_dir())
    if tars:
        import tarfile
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        with tarfile.open(tars[0]) as tf:
            tf.extractall(dest, filter="tar") if sys.version_info >= (3, 12) else tf.extractall(dest)
    elif dirs:
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(dirs[0], dest / "python", symlinks=True)
    else:
        raise RuntimeError("No Python 3.12 found: attach python-build-standalone cpython-3.12 (install_only) "
                           "or use a Kaggle image with python3.12 (the Pennyroyal wheelhouse is cp312).")
    exe = dest / "python/bin/python3.12"
    for p in (dest / "python/bin").iterdir():
        with contextlib.suppress(Exception):
            p.chmod(0o755)
    if not _usable312(str(exe)):
        raise RuntimeError(f"attached Python 3.12 at {exe} does not run or lacks headers")
    return str(exe)


# ---------------------------------------------------------------------------------------------
# draft model view (metadata only; weights are symlinked, the read-only inputs are never modified)
# ---------------------------------------------------------------------------------------------
def prepare_draft_view(target, source_root, work_root):
    target, source_root, work_root = map(Path, (target, source_root, work_root))
    configs = sorted(source_root.rglob("config.json"))
    cands = []
    for path in configs:
        cfg = json.loads(path.read_text())
        q = cfg.get("quantization_config", {})
        if q.get("quant_method") == "compressed-tensors" and "mtp_routed_experts" in q.get("config_groups", {}):
            cands.append((path.parent, cfg))
    if len(cands) != 1:
        raise RuntimeError(f"expected one INT4 MTP drafter under {source_root}, found {len(cands)}")
    source, cfg = cands[0]
    _, shards = indexed_shards(source)
    cfg = copy.deepcopy(cfg)
    q = cfg["quantization_config"]
    q["config_groups"]["mtp_routed_experts"]["targets"] = [EXPERT_TARGET]
    q["ignore"] = [DENSE_IGNORE]
    ident = json.dumps({"source": str(source.resolve()), "target": str(target.resolve()), "config": cfg}, sort_keys=True)
    view = work_root / f"draft-view-{hashlib.sha256(ident.encode()).hexdigest()[:16]}"
    view.mkdir(parents=True, exist_ok=True)
    (view / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    links = {n: source / n for n in shards}
    links["model.safetensors.index.json"] = source / "model.safetensors.index.json"
    for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json",
              "generation_config.json"):
        if (target / n).is_file():
            links[n] = target / n
    for n, src in links.items():
        dest = view / n
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not (dest.exists() or dest.is_symlink()):
            dest.symlink_to(src.resolve())
    return view


# ---------------------------------------------------------------------------------------------
# install + arguments
# ---------------------------------------------------------------------------------------------
def prepare(model_dir, draft_dir, wheel_dir):
    model_dir = str(Path(model_dir).resolve())
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", PORT)) == 0:
            raise RuntimeError(f"port {PORT} is busy")
    Path(PREFIX).mkdir(parents=True, exist_ok=True)
    Path(LOG).parent.mkdir(parents=True, exist_ok=True)
    wheels = find_unique(wheel_dir, "wheels", directory=True)
    lock = find_unique(wheel_dir, "requirements.lock")
    sglang_wheels = sorted(wheels.glob("sglang-*.whl"))
    assert len(sglang_wheels) == 1, f"expected one SGLang wheel, found {sglang_wheels}"
    marker = Path(PREFIX) / "installed-bundle.txt"
    py312 = find_python312()
    install_env = dict(os.environ, UV_OFFLINE="1", UV_PYTHON_DOWNLOADS="never", PYTHONNOUSERSITE="1")
    install_env.pop("PYTHONPATH", None)

    prebuilt = next((p for p in INPUT.rglob("sgl-intel-prebuilt.tar*") if p.is_file()), None)
    if prebuilt is not None and not Path(SGLANG).exists():
        t0 = time.time()
        flag = "-I zstd " if prebuilt.name.endswith(".zst") else ""
        subprocess.run(f"tar {flag}-xf {prebuilt} -C {PREFIX}", shell=True, check=True)
        for lc in Path(VENV).rglob("libcuda.so"):
            lc.unlink(missing_ok=True)
        marker.write_text("install")
        log(f"extracted prebuilt SGLang in {time.time() - t0:.0f}s")
    if not Path(SGLANG).exists() or not marker.is_file() or (_py_version(PYTHON) or (0, 0))[:2] != (3, 12):
        log("installing Pennyroyal SGLang offline")
        uv_wheel = sorted(wheels.glob("uv-*.whl"))
        assert len(uv_wheel) == 1, "expected one bundled uv wheel"
        uv_bin = Path(PREFIX) / "bin/uv"
        uv_bin.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(uv_wheel[0]) as z:
            member = next(n for n in z.namelist() if Path(n).name == "uv" and not n.endswith("/"))
            uv_bin.write_bytes(z.read(member))
        uv_bin.chmod(0o755)
        if Path(PYTHON).exists() and (_py_version(PYTHON) or (0, 0))[:2] != (3, 12):
            shutil.rmtree(VENV, ignore_errors=True)
        if not Path(PYTHON).exists():
            run([uv_bin, "venv", "--python", py312, VENV], env=install_env)
        install = [uv_bin, "pip", "install", "--python", PYTHON, "--no-index", "--find-links", wheels]
        run(install + ["-r", lock], env=install_env)
        run(install + ["--reinstall", "--no-deps", sglang_wheels[0]], env=install_env)
        marker.write_text("install")

    cu13 = sorted(Path(VENV).glob("lib/python*/site-packages/nvidia/cu13"))
    if not cu13 or not (cu13[0] / "bin/nvcc").is_file():
        raise RuntimeError("bundled CUDA 13 nvcc missing; is the full Pennyroyal wheelhouse attached?")
    cuda_home = str(cu13[0])
    libdir, lib64 = Path(cuda_home) / "lib", Path(cuda_home) / "lib64"
    if not lib64.exists() and not lib64.is_symlink():
        lib64.symlink_to("lib")
    for so in sorted(libdir.glob("*.so.*")):
        link = libdir / re.sub(r"\.so\..*$", ".so", so.name)
        if not link.exists() and not link.is_symlink():
            link.symlink_to(so.name)
    if not (libdir / "libcuda.so").exists():
        cands = []
        for d in ("/usr/local/nvidia/lib64", "/usr/local/nvidia/lib", "/usr/lib/x86_64-linux-gnu", "/usr/lib64"):
            cands += sorted(p for p in Path(d).glob("libcuda.so*") if p.is_file())
        if not cands:
            raise RuntimeError("GPU driver libcuda.so not found")
        (libdir / "libcuda.so").symlink_to(cands[0].resolve())
    cxx = next((c for c in ("g++-15", "g++-14", "g++-13", "g++-12", "g++-11", "g++") if shutil.which(c)), None)
    assert cxx, "host C++ compiler not found"
    cc = cxx.replace("g++", "gcc")

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    cache = f"{PREFIX}/cache"
    for name in ("huggingface", "torch", "torchinductor", "triton", "flashinfer", "cuda", "sglang/jit"):
        Path(cache, name).mkdir(parents=True, exist_ok=True)
    env.update({
        "PYTHONNOUSERSITE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_HOME": cuda_home, "CUDACXX": f"{cuda_home}/bin/nvcc",
        "PATH": f"{cuda_home}/bin:{VENV}/bin:" + env.get("PATH", ""),
        "LD_LIBRARY_PATH": f"{cuda_home}/lib64:{cuda_home}/lib:" + env.get("LD_LIBRARY_PATH", ""),
        "CC": cc, "CXX": cxx, "CUDAHOSTCXX": cxx, "TORCH_CUDA_ARCH_LIST": "12.0",
        "HF_HOME": f"{cache}/huggingface", "XDG_CACHE_HOME": cache, "TORCH_HOME": f"{cache}/torch",
        "CUDA_CACHE_PATH": f"{cache}/cuda", "TORCHINDUCTOR_CACHE_DIR": f"{cache}/torchinductor",
        "TRITON_CACHE_DIR": f"{cache}/triton", "FLASHINFER_WORKSPACE_BASE": f"{cache}/flashinfer",
        "SGLANG_CACHE_DIR": f"{cache}/sglang", "SGLANG_JIT_CACHE_DIR": f"{cache}/sglang/jit",
        "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
        "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "TOKENIZERS_PARALLELISM": "false",
        "MAX_JOBS": "8", "CMAKE_BUILD_PARALLEL_LEVEL": "8", "FLASHINFER_NINJA_JOBS": "8",
        "FLASHINFER_NVCC_THREADS": "2", "TORCHINDUCTOR_COMPILE_THREADS": "8",
        "SGLANG_ENABLE_SM120_LOWM_BF16_GEMM": "1", "SGLANG_SM120_ONLINE_MXFP8": "0",
        "SGLANG_SM120_LOWM_FP8_WEIGHT": "0", "SGLANG_SM120_LM_HEAD_FP8": "0",
        "SGLANG_MAMBA_CONV_DTYPE": "bfloat16", "SGLANG_NUMA_BIND_V2": "false",
        "SGLANG_MM_PREPROCESS_DEVICE": "cpu", "NUMPY_MADVISE_HUGEPAGE": "0",
    })

    tcfg = json.loads(Path(model_dir, "config.json").read_text())
    q = tcfg.get("quantization_config", {})
    assert q.get("quant_method") == "auto-round" and q.get("bits") == 4, "expected the Intel AutoRound INT4 checkpoint"
    indexed_shards(model_dir)
    spec = bool(draft_dir)
    draft_view = prepare_draft_view(model_dir, draft_dir, PREFIX) if spec else None

    graph_bs = sorted({1, 2, CFG["MAXREQ"], CFG["CUDAGRAPH_MAXBS"]})
    args = [SGLANG, "serve", "--model-path", model_dir, "--load-format", "safetensors",
            "--model-loader-extra-config", '{"enable_multithread_load":false}',
            "--served-model-name", SERVED_NAME, "--host", "127.0.0.1", "--port", str(PORT),
            "--tensor-parallel-size", "1", "--dtype", "bfloat16", "--quantization", "auto-round",
            "--kv-cache-dtype", CFG["KVDTYPE"], "--mem-fraction-static", str(CFG["MEMFRAC"]),
            "--context-length", str(CFG["CTX"]), "--page-size", "64",
            "--max-running-requests", str(CFG["MAXREQ"]), "--chunked-prefill-size", str(CFG["CHUNK"]),
            "--max-prefill-tokens", str(CFG["MAX_PREFILL"]),
            "--cuda-graph-max-bs-decode", str(CFG["CUDAGRAPH_MAXBS"]), "--cuda-graph-bs-decode", *map(str, graph_bs),
            "--mamba-ssm-dtype", CFG["SSM_DTYPE"], "--max-mamba-cache-size", str(CFG["MAMBA_CACHE"]),
            "--mamba-radix-cache-strategy", CFG["MAMBA_RADIX"], "--mamba-track-interval", "64",
            "--mamba-backend", CFG["LINEAR_BACKEND"], "--linear-attn-decode-backend", CFG["LINEAR_BACKEND"],
            "--linear-attn-prefill-backend", CFG["LINEAR_BACKEND"], "--moe-runner-backend", "auto",
            "--ple-offload-embedding", "--trust-remote-code", "--mm-feature-transport", "cpu",
            "--image-processor-backend", "pil", "--reasoning-parser", "qwen3", "--tool-call-parser", "qwen3_coder",
            "--default-chat-template-kwargs", '{"preserve_thinking":true}', "--watchdog-timeout", "1800",
            "--schedule-policy", "lpm", "--warmups", "structured_output", "--enable-cache-report", "--enable-metrics"]
    if CFG["PREFETCH_CHECKPOINTS"]:
        args += ["--weight-loader-prefetch-checkpoints"]
    if CFG["DROP_CACHE_AFTER_LOAD"]:
        args += ["--weight-loader-drop-cache-after-load"]
    tmpl = Path(model_dir, "chat_template.jinja")
    if tmpl.is_file():
        args += ["--chat-template", str(tmpl)]
    if not CFG["AUTOTUNE"]:
        args += ["--disable-flashinfer-autotune"]
    if CFG["GDN_MTP_CACHE_MODE"]:
        args += ["--gdn-mtp-cache-mode", CFG["GDN_MTP_CACHE_MODE"]]
    if spec:
        args += ["--speculative-algorithm", "NEXTN", "--speculative-num-steps", str(CFG["SPEC_STEPS"]),
                 "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", str(CFG["SPEC_STEPS"] + 1),
                 "--speculative-draft-model-path", str(draft_view),
                 "--speculative-draft-model-quantization", "compressed-tensors",
                 "--speculative-moe-runner-backend", "auto", "--speculative-draft-kv-cache-dtype", CFG["KVDTYPE"],
                 "--speculative-accept-threshold-single", "1.0", "--speculative-accept-threshold-acc", "1.0"]
        if CFG["FRSPEC"]:
            tok = (find_unique(wheel_dir, "hot_tokens_64k.pt", required=False)
                   or find_unique(wheel_dir, "flash-next-64k.pt", required=False))
            if tok is not None and sha256(tok) == TOKEN_MAP_SHA and sha256(Path(model_dir, "tokenizer.json")) == TOKENIZER_SHA:
                args += ["--speculative-token-map", str(tok)]
            else:
                log("FR-Spec token map missing or mismatched: drafting over the full vocabulary")
    return args, env


# ---------------------------------------------------------------------------------------------
# process management
# ---------------------------------------------------------------------------------------------
class FlashNextServer:
    def __init__(self):
        self.proc = None
        self.args = self.env = None
        self.relaunches = 0

    def start(self) -> "FlashNextServer":
        inp = find_inputs()
        log("inputs:", {k: str(v) for k, v in inp.items()})
        if not (inp["wheelhouse"] and inp["model"]):
            raise RuntimeError("attach dfranzen/pennyroyal-v253 and dfranzen/intel-qwen3.8-flash-next-w4a16-autoround")
        if healthy():
            log("server already running")
            return self
        # Do NOT pre-read the 185 GB checkpoint folder: on Kaggle it competed with SGLang's own in-order shard
        # prefetch for the input mount's bandwidth (shards went from ~20 s to ~85 s each while it ran, and the
        # folder does not fit the page cache anyway). Only the small drafter is warmed.
        if inp["draft"] and CFG.get("PRECACHE_DRAFT", True):
            threading.Thread(target=precache, args=(str(inp["draft"]),), daemon=True).start()
        self.args, self.env = prepare(inp["model"], inp["draft"], inp["wheelhouse"])
        self._launch()
        threading.Thread(target=self._watchdog, daemon=True).start()
        return self

    def _launch(self) -> None:
        with open(LOG, "ab", buffering=0) as fh:
            self.proc = subprocess.Popen(self.args, env=self.env, stdout=fh, stderr=subprocess.STDOUT,
                                         start_new_session=True)
        log(f"SGLang pid {self.proc.pid} -> {LOG}")

    def _watchdog(self) -> None:
        """Relaunch the server (at most twice) if it dies during the run."""
        while True:
            time.sleep(10)
            if self.proc is not None and self.proc.poll() is not None and self.relaunches < 2:
                log(f"server exited with code {self.proc.returncode}; relaunching")
                tail()
                self.relaunches += 1
                with contextlib.suppress(Exception):
                    os.killpg(self.proc.pid, signal.SIGKILL)
                time.sleep(5)
                self._launch()

    def wait(self, deadline_epoch: float, poll: float = 5.0) -> bool:
        last = 0.0
        while time.time() < deadline_epoch:
            if healthy():
                log("server healthy; warming up")
                return warmup()
            if time.time() - last > 60:
                last = time.time()
                log("still loading: " + _last_progress())
            if self.proc is not None and self.proc.poll() is not None and self.relaunches >= 2:
                tail()
                return False
            time.sleep(poll)
        return healthy()


def healthy(timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{URL}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def warmup() -> bool:
    """Compile the vision / prefill kernels for typical screenshot shapes before the first game."""
    import base64
    import io

    from PIL import Image
    ok = True
    for w, h in ((1024, 640), (1024, 576), (640, 480)):
        buf = io.BytesIO()
        Image.new("RGB", (w, h), (40, 44, 52)).save(buf, format="JPEG")
        body = {"model": SERVED_NAME, "max_tokens": 4, "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}},
                    {"type": "text", "text": "Say ok."}]}]}
        try:
            req = urllib.request.Request(f"{URL}/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=180).read()
        except Exception as e:  # noqa: BLE001
            log("warm-up failed:", repr(e)[:200])
            ok = False
    return ok


def _last_progress() -> str:
    """The latest progress fragment of serve.log (e.g. 'Loading safetensors checkpoint shards: 63% ...')."""
    try:
        with open(LOG, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 4000))
            text = f.read().decode(errors="replace")
        frag = re.split(r"[\r\n]", text.strip())[-1]
        return frag[-160:]
    except Exception:
        return "(no log yet)"


def tail(n: int = 6000) -> None:
    with contextlib.suppress(Exception), open(LOG, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - n))
        print(f.read().decode(errors="replace"))
