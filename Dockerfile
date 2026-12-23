# syntax=docker/dockerfile:1
# Fast-Boot CUDA/PyTorch GPU Image for RunPod (~25s to GPU)
#
# Bakes CUDA 12.8.1 / PyTorch 2.8.0 runtime, ffmpeg (NVENC via host driver), git,
# openssh-server, Whisper/ASR, audio-separator/RoFormer, Studio-Voice restoration
# deps (VoiceRestore + LavaSR 48 kHz), SAM 2.1, RapidOCR (--no-deps), and
# SHA-256-verified OpenCV YuNet face detection model.
#
# SECURITY INVARIANT:
#   ZERO secrets, ZERO API keys, ZERO credentials, and ZERO COPY/ADD repo files.

ARG BASE_IMAGE=runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404
FROM ${BASE_IMAGE}

ARG BASE_IMAGE=runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404
ARG GIT_SHA=unknown
ARG BUILT_UTC=unknown
ARG SAM2_BUILD_CUDA=0

LABEL org.opencontainers.image.title="runpod-fast-boot-image" \
      org.opencontainers.image.description="Zero-secret CUDA/PyTorch fast-boot container image for RunPod GPU jobs" \
      org.opencontainers.image.source="https://github.com/AndoArmy/runpod-fast-boot-image" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.created="${BUILT_UTC}"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    UV_BREAK_SYSTEM_PACKAGES=1 \
    NVIDIA_DRIVER_CAPABILITIES=all \
    REVIEW_OCR_PKGS=/root/.local/share/ai-content-engine/reviewer-pkgs \
    AE_YUNET=/root/.local/share/ai-content-engine/models/face_detection_yunet_2023mar.onnx \
    NOMAD_BAKED_MARKER=/opt/nomad-runpod-baked.json

# 1. System runtime: ffmpeg (NVENC via host NVIDIA_DRIVER_CAPABILITIES=all), git, sshd, audio libs
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        git \
        openssh-server \
        libsndfile1 \
        sox \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /run/sshd /nomad /content \
    && ffmpeg -version >/dev/null \
    && git --version >/dev/null \
    && test -x /usr/sbin/sshd

# 2. Core GPU media/ASR/audio packages + CUDA 12 shared libs for ctranslate2/onnxruntime-gpu
RUN python3 -m pip install --no-cache-dir uv \
    && uv pip install --system --no-cache \
        "faster-whisper" \
        "onnx-asr" \
        "onnxruntime-gpu" \
        "audio-separator[gpu]" \
        "audioread" \
        "opencv-python-headless" \
        "scipy" \
        "soundfile" \
        "Pillow" \
        "pyloudnorm" \
        "open-clip-torch" \
        "nvidia-cublas-cu12" \
        "nvidia-cudnn-cu12" \
    && python3 - <<'PY'
import pathlib, site, subprocess

subdirs = (
    ("nvidia", "cublas", "lib"),
    ("nvidia", "cudnn", "lib"),
    ("nvidia", "cuda_nvrtc", "lib"),
    ("nvidia", "cuda_runtime", "lib"),
)
lib_dirs = []
for root in site.getsitepackages():
    for parts in subdirs:
        cand = pathlib.Path(root).joinpath(*parts)
        if cand.is_dir():
            lib_dirs.append(str(cand.resolve()))
lib_dirs = list(dict.fromkeys(lib_dirs))
if lib_dirs:
    pathlib.Path("/etc/ld.so.conf.d/nvidia-cu12.conf").write_text("\n".join(lib_dirs) + "\n", encoding="utf-8")
    subprocess.run(["ldconfig"], check=True)
PY

# 3. SAM 2.1 + Studio-Voice restoration deps (VoiceRestore v2 + LavaSR v2 48 kHz BWE; --no-deps preserves CUDA PyTorch)
RUN SAM2_BUILD_CUDA=${SAM2_BUILD_CUDA} uv pip install --system --no-cache --no-build-isolation \
        "git+https://github.com/facebookresearch/sam2.git" \
    && uv pip install --system --no-cache \
        "matplotlib" \
        "encodec" \
        "huggingface_hub" \
        "transformers>=4.56,<5" \
        "torchdiffeq==0.2.4" \
        "jaxtyping" \
        "gateloop-transformer==0.2.5" \
    && uv pip install --system --no-cache --no-deps \
        "x-transformers==1.34.0" \
    && uv pip install --system --no-cache --no-deps \
        "vocos @ git+https://github.com/langtech-bsc/vocos.git@matcha" \
    && uv pip install --system --no-cache --no-deps \
        "git+https://github.com/ysharma3501/LavaSR.git"

# 4. Reviewer OCR (RapidOCR --no-deps so onnxruntime-gpu/opencv-python-headless stay intact) + SHA-256 YuNet
RUN mkdir -p "${REVIEW_OCR_PKGS}" "$(dirname "${AE_YUNET}")" \
    && uv pip install --no-cache --target "${REVIEW_OCR_PKGS}" --no-deps \
        "rapidocr-onnxruntime==1.4.4" \
        "pyclipper" \
        "shapely" \
        "pyyaml" \
        "six" \
        "tqdm" \
    && python3 - <<'PY'
import hashlib, os, pathlib, site, urllib.request

ocr_dir = pathlib.Path(os.environ["REVIEW_OCR_PKGS"])
sp = site.getsitepackages()
if sp and os.path.isdir(sp[0]):
    pathlib.Path(sp[0], "nomad_reviewer_pkgs.pth").write_text(str(ocr_dir) + "\n", encoding="utf-8")

yunet_url = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
want_sha = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
yunet_dest = pathlib.Path(os.environ["AE_YUNET"])
with urllib.request.urlopen(yunet_url, timeout=120) as resp:
    data = resp.read()
got_sha = hashlib.sha256(data).hexdigest()
if got_sha != want_sha:
    raise RuntimeError(f"YuNet SHA-256 mismatch: expected {want_sha}, got {got_sha}")
tmp = yunet_dest.with_suffix(".part")
tmp.write_bytes(data)
tmp.replace(yunet_dest)
PY

# 5. Build-time verification + write canonical /opt/nomad-runpod-baked.json manifest marker
RUN BASE_IMAGE="${BASE_IMAGE}" GIT_SHA="${GIT_SHA}" BUILT_UTC="${BUILT_UTC}" python3 - <<'PY'
import hashlib, importlib, json, os, pathlib, shutil, sys

for mod in (
    "torch",
    "faster_whisper",
    "onnx_asr",
    "onnxruntime",
    "audio_separator.separator",
    "audioread",
    "cv2",
    "scipy",
    "soundfile",
    "PIL",
    "pyloudnorm",
    "open_clip",
    "sam2",
    "matplotlib",
    "encodec",
    "transformers",
    "x_transformers",
    "torchdiffeq",
    "jaxtyping",
    "gateloop_transformer",
    "vocos",
    "LavaSR",
):
    importlib.import_module(mod)

import cv2
assert hasattr(cv2, "FaceDetectorYN"), "OpenCV missing FaceDetectorYN"

ocr_dir = pathlib.Path(os.environ["REVIEW_OCR_PKGS"])
if str(ocr_dir) not in sys.path:
    sys.path.insert(0, str(ocr_dir))
from rapidocr_onnxruntime import RapidOCR
assert RapidOCR() is not None, "RapidOCR failed to initialize"

yunet_path = pathlib.Path(os.environ["AE_YUNET"])
yunet_sha = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
assert yunet_path.is_file() and hashlib.sha256(yunet_path.read_bytes()).hexdigest() == yunet_sha, "YuNet invalid"
assert shutil.which("ffmpeg") and shutil.which("git") and os.access("/usr/sbin/sshd", os.X_OK)

schema = "nomad.runpod_baked.v1"
colab_packages = [
    "faster-whisper",
    "onnx-asr",
    "onnxruntime-gpu",
    "audio-separator[gpu]",
    "audioread",
    "opencv-python-headless",
    "scipy",
    "soundfile",
    "Pillow",
    "pyloudnorm",
    "open-clip-torch",
]
ocr_packages = [
    "rapidocr-onnxruntime==1.4.4",
    "pyclipper",
    "shapely",
    "pyyaml",
    "six",
    "tqdm",
]
ocr_runtime_packages = [
    ["onnxruntime", "onnxruntime-gpu"],
    ["cv2", "opencv-python-headless"],
    ["PIL", "Pillow"],
]
yunet_name = "face_detection_yunet_2023mar.onnx"
sam2_git_spec = "git+https://github.com/facebookresearch/sam2.git"
studio_voice_deps = ["matplotlib", "encodec"]
studio_voice_no_deps = [
    "x-transformers==1.34.0",
    "vocos @ git+https://github.com/langtech-bsc/vocos.git@matcha",
    "git+https://github.com/ysharma3501/LavaSR.git",
]

canonical_spec = {
    "schema": schema,
    "colab_packages": colab_packages,
    "ocr_packages": ocr_packages,
    "ocr_runtime_packages": ocr_runtime_packages,
    "yunet_name": yunet_name,
    "yunet_sha256": yunet_sha,
    "sam2_git_spec": sam2_git_spec,
    "studio_voice_deps": studio_voice_deps,
    "studio_voice_no_deps": studio_voice_no_deps,
}
manifest_digest = hashlib.sha256(
    json.dumps(canonical_spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()

marker = {
    "schema": schema,
    "base_image": os.environ.get("BASE_IMAGE", ""),
    "git_sha": os.environ.get("GIT_SHA", "unknown"),
    "built_utc": os.environ.get("BUILT_UTC", "unknown"),
    "manifest_digest": manifest_digest,
    "colab_packages": colab_packages,
    "review_ocr_packages": ocr_packages,
    "review_ocr_pkgs_dir": str(ocr_dir),
    "ae_yunet": str(yunet_path),
    "yunet_name": yunet_name,
    "yunet_sha256": yunet_sha,
    "features": {
        "ffmpeg": True,
        "git": True,
        "openssh_server": True,
        "audio_separator_roformer": True,
        "audioread": True,
        "voicerestore_deps": True,
        "lavasr": True,
        "faster_whisper": True,
        "onnx_asr": True,
        "sam2": True,
        "rapidocr": True,
        "yunet": True,
        "cu12_ldconfig": pathlib.Path("/etc/ld.so.conf.d/nvidia-cu12.conf").is_file(),
    },
}
marker_path = pathlib.Path(os.environ["NOMAD_BAKED_MARKER"])
marker_path.parent.mkdir(parents=True, exist_ok=True)
marker_path.write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(f"Wrote {marker_path} (manifest_digest={manifest_digest})")
PY
