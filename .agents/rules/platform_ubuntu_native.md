# Platform Rule: K13 AI Hub on Ubuntu Desktop (native, no containers)

- Hardware: Intel Core Ultra 7 256V (Lunar Lake) with Arc 140V iGPU + NPU, 16 GB shared RAM. OS: Ubuntu Desktop. Services run under **systemd**.
- Chat: **llama.cpp** `llama-server` (Vulkan, GGUF) on the GPU, started by `openvino/server.py` (port 11434). Embeddings: **OpenVINO** (bge-base, 768 dims) on the NPU, CPU fallback. Vector DB: native **Qdrant** on 6333.
- No Docker, no containers, no Ollama. Use `scripts/k13ctl.sh`, `scripts/install.sh`, `scripts/install-llama.sh`, `scripts/update.sh`.
