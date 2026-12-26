import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2


HERE = Path(__file__).resolve().parent.parent


CPU_THREADS = os.cpu_count() or 4


POOL = ThreadPoolExecutor(max_workers=CPU_THREADS)  # OpenCV / numpy / onnxruntime release the GIL


IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


SKIP = "-"  # type a single dash as the English to leave that bubble completely untouched


OUT_DIR = HERE / "output"
cv2.setNumThreads(CPU_THREADS)
