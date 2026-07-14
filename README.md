# Adaptive LLM Inference System

An adaptive inference engine for Large Language Models (LLMs) that dynamically routes student queries to different generation strategies based on input characteristics and memory constraints. 

## Features

This assistant supports four distinct inference strategies:
1. **Baseline**: Standard autoregressive text generation without KV cache optimization (`use_cache=False`).
2. **KV Cache**: Accelerated generation leveraging key-value caching (`use_cache=True`).
3. **Quantized**: 8-bit quantized model execution (`bitsandbytes`) for low-memory environments.
4. **Speculative Decoding**: Highly accelerated decoding using Hugging Face's built-in assistant models or **Prompt Lookup Decoding** for structural/repetitive queries.

---

## Core Improvements Added

* **Memory Optimization (Lazy Loading)**: All LLM models are loaded on demand and cached dynamically. Unused models are automatically unloaded from memory (with explicit GPU cache flushes) when switching strategies.
* **True Speculative Verification**: Replaced the mocked chunked generation loops with native Hugging Face speculative execution, boosting inference speed by avoiding $O(N^2)$ prefix recomputation.
* **Corrected Baseline Benchmarking**: Disables KV cache in the baseline strategy to accurately highlight the latency improvements when switching to `kv_cache`.
* **SSL Proxy Bypass**: Integrated secure-connection bypass configurations for environments with corporate proxies or custom SSL certificates.

---

## Setup & Local Run

### Prerequisites
- Python 3.10 or higher
- PyTorch (with CUDA for GPU acceleration)

### Installation
1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd Adaptive-llm-inference-system
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the App
* **Streamlit Web Dashboard**:
  ```bash
  streamlit run app.py
  ```
* **Command Line (CLI) Interface**:
  ```bash
  python main.py
  ```

---

## Running on Google Colab (GPU)

You can run this entire application on a free Google Colab T4/A100 GPU and tunnel the web dashboard to your local machine.

For detailed notebook cells and configuration instructions, see the [colab_gpu_guide.md](https://github.com/your-username/Adaptive-llm-inference-system/blob/master/colab_gpu_guide.md) or follow the guide in the setup logs.
