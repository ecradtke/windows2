# Platform Rule: K13 AI Hub on Windows (native, no containers, no WSL)

- Hardware: Intel Core Ultra 7 256V (Lunar Lake) with Arc 140V iGPU + NPU (Intel AI Boost), 16 GB shared RAM. OS: Windows 11. Services are background processes supervised by `scripts/k13win.py`, started at logon by Task Scheduler.
- Chat: **llama.cpp** `llama-server.exe` (Vulkan, GGUF) on the GPU, started by `openvino/server.py` (port 11434). Embeddings: **OpenVINO** (bge-base, 768 dims) on the NPU, CPU fallback. Vector DB: native **Qdrant** (`qdrant.exe`) on 6333.
- No Docker, no WSL, no Ollama. Use `scripts\k13ctl`, `scripts\install.cmd`, `scripts\install-llama.cmd`, `scripts\update.cmd`.
