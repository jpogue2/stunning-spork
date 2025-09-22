#!/usr/bin/env python3
import argparse, csv, os, platform, subprocess, sys, time, importlib, math, re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# --- YAML bootstrap ---
try:
    import yaml
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pyyaml>=6.0"])
    import yaml

def run(cmd, env=None, check=True):
    print(f"[run] {' '.join(cmd)}")
    return subprocess.run(cmd, check=check, env=env)

def ensure_venv(venv_dir: str):
    if os.path.isdir(venv_dir): return
    print(f"[venv] creating {venv_dir} ...")
    run([sys.executable, "-m", "venv", venv_dir])

def venv_python(venv_dir: str) -> str:
    return os.path.join(venv_dir, "Scripts" if platform.system()=="Windows" else "bin", "python.exe" if platform.system()=="Windows" else "python")

def pip_install(py: str, packages: List[str]):
    if not packages: return
    run([py, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    run([py, "-m", "pip", "install", *packages])

def pick_device(requested: str) -> str:
    if requested and requested != "auto": return requested
    try:
        import torch
        if torch.cuda.is_available(): return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available(): return "mps"
    except Exception: pass
    return "cpu"

def synchronize_if_needed(device: str):
    if device == "cuda":
        try:
            import torch; torch.cuda.synchronize()
        except Exception: pass

# --- Config dataclasses ---
@dataclass
class Defaults:
    device: str = "auto"
    precision: str = "fp32"
    warmup_runs: int = 3
    timed_runs: int = 10
    batch_size: int = 1
    seq_len: int = 128
    image_size: int = 224
    extra_pip: List[str] = field(default_factory=list)

@dataclass
class ModelCfg:
    name: str
    kind: str
    # Common:
    device: Optional[str] = None
    precision: Optional[str] = None
    warmup_runs: Optional[int] = None
    timed_runs: Optional[int] = None
    batch_size: Optional[int] = None
    seq_len: Optional[int] = None
    image_size: Optional[int] = None
    extra_pip: List[str] = field(default_factory=list)
    # HF common
    model_id: Optional[str] = None
    # YOLO
    use_trt: Optional[bool] = None
    # DINOv2
    dinov2_variant: Optional[str] = None
    # ASR
    sample_rate: Optional[int] = None
    duration_s: Optional[float] = None
    # ONNX / TRT
    onnx_url: Optional[str] = None
    engine_path: Optional[str] = None
    # External TTS
    entrypoint: Optional[str] = None

# --- Runners ---

def run_ultralytics_yolo(cfg: ModelCfg, defaults: Defaults, device: str) -> Dict[str, Any]:
    from ultralytics import YOLO
    import numpy as np, time

    bs = cfg.batch_size or defaults.batch_size
    im = cfg.image_size or defaults.image_size
    model = YOLO(cfg.model_id or "yolov8n.pt")

    # Optional: export to TensorRT on Jetson/Windows with TRT installed
    if getattr(cfg, "use_trt", False):
        engine_path = model.export(format="engine", imgsz=im)  # returns Path
        model = YOLO(str(engine_path))

    # Build a LIST of HxWx3 uint8 images (RGB). Do NOT pass a single 4D array.
    imgs = [ (np.random.rand(im, im, 3) * 255).astype("uint8") for _ in range(bs) ]

    # Ultralytics device argument works with "cpu" or "0"/0 for first CUDA GPU
    ultra_device = "0" if device == "cuda" else "cpu"

    # Warmup
    for _ in range(cfg.warmup_runs or defaults.warmup_runs):
        _ = model.predict(source=imgs, imgsz=im, device=ultra_device, stream=False, verbose=False)

    # Timed
    t_runs = cfg.timed_runs or defaults.timed_runs
    t0 = time.perf_counter()
    for _ in range(t_runs):
        _ = model.predict(source=imgs, imgsz=im, device=ultra_device, stream=False, verbose=False)
    if device == "cuda":
        try:
            import torch; torch.cuda.synchronize()
        except Exception:
            pass
    total = time.perf_counter() - t0

    return dict(batch_size=bs, seq_len=None, image_size=im, total_s=total, per_run_ms=1000 * total / t_runs)


def run_dinov2_features(cfg: ModelCfg, defaults: Defaults, device: str) -> Dict[str, Any]:
    """
    Loads DINOv2 via torch.hub (facebookresearch/dinov2) and runs forward on synthetic images.
    """
    import torch, numpy as np
    bs = cfg.batch_size or defaults.batch_size
    im = cfg.image_size or 518
    variant = cfg.dinov2_variant or "dinov2_vits14"
    model = torch.hub.load("facebookresearch/dinov2", variant)
    model.eval()
    x = torch.randn(bs, 3, im, im)
    if device=="cuda":
        model = model.to("cuda")
        if (cfg.precision or defaults.precision)=="fp16":
            model = model.half(); x = x.half()
        x = x.to("cuda")
    # warmup
    with torch.no_grad():
        for _ in range(cfg.warmup_runs or defaults.warmup_runs):
            _ = model(x)
    synchronize_if_needed(device)
    t_runs = cfg.timed_runs or defaults.timed_runs
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(t_runs):
            _ = model(x)
    synchronize_if_needed(device)
    total = time.perf_counter() - t0
    return dict(batch_size=bs, seq_len=None, image_size=im, total_s=total, per_run_ms=1000*total/t_runs)

def run_hf_asr(cfg: ModelCfg, defaults: Defaults, device: str) -> Dict[str, Any]:
    """
    Transformers pipeline('automatic-speech-recognition') with synthetic audio.
    """
    import numpy as np, soundfile as sf
    from transformers import pipeline
    sr = cfg.sample_rate or 16000
    dur = cfg.duration_s or 10.0
    bs = cfg.batch_size or 1
    # synthetic speech-like noise
    t = np.arange(int(sr*dur))/sr
    wav = (0.1*np.sin(2*np.pi*220*t)).astype("float32")
    wavs = [wav.copy() for _ in range(bs)]
    task = pipeline("automatic-speech-recognition", model=cfg.model_id, device=0 if device=="cuda" else -1, torch_dtype="auto")
    # warmup
    for _ in range(cfg.warmup_runs or defaults.warmup_runs):
        _ = task(wavs[0])
    synchronize_if_needed(device)
    t_runs = cfg.timed_runs or defaults.timed_runs
    t0 = time.perf_counter()
    for _ in range(t_runs):
        for w in wavs:
            _ = task(w)
    synchronize_if_needed(device)
    total = time.perf_counter() - t0
    # normalize per "run" = one batch of size bs
    return dict(batch_size=bs, seq_len=None, image_size=None, total_s=total, per_run_ms=1000*total/t_runs)

def run_hf_llm(cfg: ModelCfg, defaults: Defaults, device: str) -> Dict[str, Any]:
    """
    Text generation (causal LM) timing with Transformers.generate on a fixed prompt.
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    prompt = "You are on a Jetson device. Summarize why TensorRT helps inference speed in one sentence."
    bs = cfg.batch_size or 1
    seq_len = cfg.seq_len or defaults.seq_len
    dtype = torch.float16 if (cfg.precision or defaults.precision)=="fp16" else torch.float32
    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, torch_dtype=dtype, device_map="auto" if device=="cuda" else None)
    if device=="cuda" and "auto" not in str(getattr(model, "hf_device_map", "")):
        model = model.to("cuda")
    inputs = tok([prompt]*bs, return_tensors="pt", padding=True, truncation=True, max_length=seq_len)
    if device=="cuda": inputs = {k:v.to("cuda") for k,v in inputs.items()}
    gen_kwargs = dict(max_new_tokens=64, do_sample=False)
    # warmup
    _ = model.generate(**inputs, **gen_kwargs)
    synchronize_if_needed(device)
    t_runs = cfg.timed_runs or defaults.timed_runs
    t0 = time.perf_counter()
    for _ in range(t_runs):
        _ = model.generate(**inputs, **gen_kwargs)
    synchronize_if_needed(device)
    total = time.perf_counter() - t0
    return dict(batch_size=bs, seq_len=seq_len, image_size=None, total_s=total, per_run_ms=1000*total/t_runs)

def run_onnx_trt(cfg: ModelCfg, defaults: Defaults, device: str) -> Dict[str, Any]:
    import numpy as np, onnxruntime as ort, os, urllib.request, time

    src = cfg.onnx_url
    # Allow local file path or URL
    if os.path.isfile(src):
        model_path = src
    else:
        os.makedirs(".cache_onnx", exist_ok=True)
        model_path = os.path.join(".cache_onnx", os.path.basename(src))
        if not os.path.exists(model_path):
            print(f"[onnx] downloading {src}")
            urllib.request.urlretrieve(src, model_path)

    providers = ["CPUExecutionProvider"]

    sess = ort.InferenceSession(model_path, providers=providers)

    bs = cfg.batch_size or defaults.batch_size

    # --- infer expected shape: [N, C, H, W] (often [1,3,544,960] for PeopleNet) ---
    inp = sess.get_inputs()[0]
    shape = inp.shape  # may include None/'-1' for dynamic
    # Fallbacks if dynamic:
    C = int(shape[1]) if isinstance(shape[1], int) else 3
    H = int(shape[2]) if isinstance(shape[2], int) else (getattr(cfg, "image_size", None) or defaults.image_size)
    W = int(shape[3]) if isinstance(shape[3], int) else (getattr(cfg, "image_size", None) or defaults.image_size)

    x = np.random.randn(bs, C, H, W).astype(np.float32)

    # warmup
    for _ in range(cfg.warmup_runs or defaults.warmup_runs):
        _ = sess.run(None, {inp.name: x})

    t_runs = cfg.timed_runs or defaults.timed_runs
    t0 = time.perf_counter()
    for _ in range(t_runs):
        _ = sess.run(None, {inp.name: x})
    total = time.perf_counter() - t0

    return dict(batch_size=bs, seq_len=None, image_size=f"{H}x{W}", total_s=total, per_run_ms=1000*total/t_runs)

def run_tensorrt_engine(cfg: ModelCfg, defaults: Defaults, device: str) -> Dict[str, Any]:
    """
    Direct TensorRT engine (.engine) load & run via pycuda+pytrt is possible,
    but ONNX Runtime TRT EP above is simpler. Keeping this as a stub for users
    who already have an engine and a small runner installed.
    """
    raise RuntimeError("tensorrt_engine runner not implemented in this example. Use onnx_trt or add your engine loader.")

def run_external_tts(cfg: ModelCfg, defaults: Defaults, device: str) -> Dict[str, Any]:
    """
    Calls a user-provided adapter function 'module:function' that returns a numpy float32 mono waveform.
    Signature: generate(text:str, sample_rate:int, seconds:int) -> np.ndarray
    """
    import importlib, numpy as np
    assert cfg.entrypoint and ":" in cfg.entrypoint, "external_tts requires entrypoint='module:function'"
    mod_name, fn_name = cfg.entrypoint.split(":")
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name)
    text = "Jetson benchmarking text to speech for timing only."
    sr = cfg.sample_rate or 22050
    sec = int(cfg.duration_s or 10)
    bs = cfg.batch_size or 1
    # warmup
    _ = fn(text, sr, sec)
    synchronize_if_needed(device)
    t_runs = cfg.timed_runs or defaults.timed_runs
    t0 = time.perf_counter()
    for _ in range(t_runs):
        for _b in range(bs):
            wav = fn(text, sr, sec)
            assert wav.dtype==np.float32
    synchronize_if_needed(device)
    total = time.perf_counter() - t0
    return dict(batch_size=bs, seq_len=None, image_size=None, total_s=total, per_run_ms=1000*total/t_runs)

# --- Main orchestration (unchanged structure, extended routing) ---

def jetson_versions():
    info = {"platform": platform.platform()}
    try:
        l4t = subprocess.check_output(["bash","-lc","cat /etc/nv_tegra_release"]).decode()
        m = re.search(r"R(\d+)\.(\d+)\.(\d+)", l4t)
        if m: info["l4t_release"] = f"{m.group(1)}.{m.group(2)}.{m.group(3)}"
    except Exception: pass
    try:
        import tensorrt as trt
        info["tensorrt"] = trt.__version__
    except Exception: pass
    return info

def main():
    ap = argparse.ArgumentParser(description="Install deps & benchmark multiple ML models (Jetson-friendly).")
    ap.add_argument("--config", default="models.yml")
    ap.add_argument("--venv", default=".venv")
    ap.add_argument("--no-venv", action="store_true")
    ap.add_argument("--results", default="results.csv")
    args = ap.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    defaults = Defaults(**(cfg.get("defaults") or {}))
    models_cfgs = [ModelCfg(**m) for m in (cfg.get("models") or [])]

    py = sys.executable
    if not args.no_venv:
        ensure_venv(args.venv)
        py = venv_python(args.venv)
        pip_install(py, [])  # basic tooling upgrade

    # Aggregate per-model pip (avoid 'torch' here; install Jetson wheel manually)
    base_packages = set(defaults.extra_pip or [])
    for m in models_cfgs:
        for p in (m.extra_pip or []):
            base_packages.add(p)
    pip_install(py, sorted(base_packages))

    if py != sys.executable:
        env = os.environ.copy(); env["BM_RELAUNCHED"]="1"
        run([py, __file__, "--config", args.config, "--no-venv", "--results", args.results], env=env)
        return

    if platform.system() != "Linux":
        print("[info] Jetson version check skipped (not Linux)")
    else:
        print("[jetson]", jetson_versions())

    device_global = pick_device(defaults.device)
    rows = []
    for m in models_cfgs:
        print(f"\n=== Benchmarking: {m.name} ({m.kind}) ===")
        device = pick_device(m.device or defaults.device)
        try:
            if m.kind == "ultralytics_yolo":
                res = run_ultralytics_yolo(m, defaults, device); framework="Ultralytics"
            elif m.kind == "dinov2_features":
                res = run_dinov2_features(m, defaults, device); framework="PyTorch+DINOv2"
            elif m.kind == "onnx_trt":
                res = run_onnx_trt(m, defaults, device); framework="ONNXRuntime+TRT"
            elif m.kind == "tensorrt_engine":
                res = run_tensorrt_engine(m, defaults, device); framework="TensorRT"
            elif m.kind == "hf_asr":
                res = run_hf_asr(m, defaults, device); framework="Transformers ASR"
            elif m.kind == "hf_llm":
                res = run_hf_llm(m, defaults, device); framework="Transformers LLM"
            elif m.kind == "external_tts":
                res = run_external_tts(m, defaults, device); framework="External TTS"
            else:
                raise ValueError(f"Unknown kind: {m.kind}")

            row = dict(
                name=m.name, framework=framework, device=device,
                precision=m.precision or defaults.precision,
                batch_size=res["batch_size"], seq_len=res.get("seq_len"),
                image_size=res.get("image_size"),
                warmup_runs=m.warmup_runs or defaults.warmup_runs,
                timed_runs=m.timed_runs or defaults.timed_runs,
                total_s=round(res["total_s"], 6),
                per_run_ms=round(res["per_run_ms"], 3),
            )
            print(f"[result] {row}")
            rows.append(row)
        except Exception as e:
            print(f"[error] {m.name}: {e}")
            rows.append({
                "name": m.name, "framework": m.kind, "device": device,
                "precision": m.precision or defaults.precision,
                "batch_size": m.batch_size or defaults.batch_size,
                "seq_len": m.seq_len or defaults.seq_len,
                "image_size": m.image_size or defaults.image_size,
                "warmup_runs": m.warmup_runs or defaults.warmup_runs,
                "timed_runs": m.timed_runs or defaults.timed_runs,
                "total_s": None, "per_run_ms": None,
            })

    # write CSV
    fieldnames = ["name","framework","device","precision","batch_size","seq_len","image_size","warmup_runs","timed_runs","total_s","per_run_ms"]
    with open(args.results, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames); w.writeheader()
        for r in rows: w.writerow(r)
    print(f"\n[done] Wrote results to {args.results}")

if __name__ == "__main__":
    main()
