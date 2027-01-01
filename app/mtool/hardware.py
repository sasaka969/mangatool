import os

from .config import CPU_THREADS
from .ocr import ocr_available


def hardware_report(light=False):
    """light: do not load PyTorch (slow and heavy), only look at which build is installed."""
    lines = [f"CPU: {CPU_THREADS} of {os.cpu_count()} threads in use"]
    try:
        import onnxruntime as ort
        prov = ort.get_available_providers()
        gpu = [p for p in prov if p in ("CUDAExecutionProvider", "DmlExecutionProvider",
                                        "CoreMLExecutionProvider", "ROCMExecutionProvider")]
        lines.append(f"AI detector (onnxruntime {ort.__version__}): "
                     + (f"GPU via {', '.join(gpu)}" if gpu else
                        "CPU only - pip install onnxruntime-directml (Windows) or onnxruntime-gpu (NVIDIA)"))
    except ImportError:
        lines.append("AI detector: not installed - pip install onnxruntime-directml (or onnxruntime-gpu)")
    if ocr_available() and light:
        from importlib.metadata import PackageNotFoundError, version
        try:
            build = "NVIDIA GPU build" if "+cu" in version("torch") else "standard build"
        except PackageNotFoundError:
            build = "PyTorch not found"
        lines.append(f"Japanese reader: installed ({build})")
    elif ocr_available():
        try:
            import torch
            if torch.cuda.is_available():
                lines.append(f"Japanese reader: GPU ({torch.cuda.get_device_name(0)})")
            else:
                lines.append("Japanese reader: CPU (GPU needs an NVIDIA card and CUDA PyTorch, see README)")
        except ImportError:
            lines.append("Japanese reader: installed")
    else:
        lines.append("Japanese reader: not installed - python mangatool.py setup --ocr")
    try:
        import psutil
        lines.append(f"RAM: {psutil.virtual_memory().total / 2**30:.0f} GB")
    except ImportError:
        pass
    return "\n".join(lines)
