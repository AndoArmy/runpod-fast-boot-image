# runpod-fast-boot-image

Zero-secret CUDA/PyTorch container image published to GitHub Container Registry (`ghcr.io`) for fast-boot GPU workloads on RunPod.

## Image

```
ghcr.io/andoarmy/runpod-fast-boot-image:latest
```

Additional tags published on each build:
- `cu1281-torch280`
- `sha-<commit>`

## Included Stack

- **Base:** `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (CUDA 12.8.1, PyTorch 2.8.0, Ubuntu 24.04)
- **System runtime:** `ffmpeg` (NVENC-ready via `NVIDIA_DRIVER_CAPABILITIES=all`), `git`, `openssh-server`, `libsndfile1`, `sox`, `uv`
- **Python packages:**
  - `faster-whisper`, `onnx-asr`, `onnxruntime-gpu`
  - `audio-separator[gpu]`, `audioread`, `soundfile`, `scipy`, `pyloudnorm`
  - `opencv-python-headless`, `Pillow`, `open-clip-torch`
  - `nvidia-cublas-cu12`, `nvidia-cudnn-cu12` (registered via `/etc/ld.so.conf.d/nvidia-cu12.conf`)
  - `sam2` (`facebookresearch/sam2`)
  - `matplotlib`, `encodec`, `huggingface_hub`, `x-transformers==1.34.0`, `vocos`, `LavaSR`
  - `rapidocr-onnxruntime==1.4.4` + `pyclipper`, `shapely`, `pyyaml`, `six`, `tqdm` (`--no-deps`)
- **Pre-cached public model:** OpenCV Zoo `face_detection_yunet_2023mar.onnx` (SHA-256 verified at build time)
- **Manifest marker:** `/opt/nomad-runpod-baked.json` (`schema: nomad.runpod_baked.v1`)

## Security

This repository and built image contain **zero secrets, zero credentials, and zero proprietary code**. The `Dockerfile` uses an empty build context with no `COPY` or `ADD` instructions.
