# EdgeAR

**Deploying a 14B Autoregressive Text-to-Image Model on Edge GPUs**

IERG5230 · The Chinese University of Hong Kong

| Author | Student ID |
| --- | --- |
| Yuang Ai | 1155281977 |
| Kaituo Feng | 1155251142 |
| Jiangshan Wang | 1155281975 |

## Setup

Requires Linux x86_64, Python 3.11, and an NVIDIA CUDA GPU with BF16 support.

```bash
cd EdgeAR
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

## Download Model Weights

Download the desired checkpoint from [Hugging Face](https://huggingface.co/shallowdream204/EdgeAR). No login is required. Run one of the following commands from the EdgeAR code directory:

```bash
# BF16
.venv/bin/hf download shallowdream204/EdgeAR --include 'EdgeAR-14B-64x/*' --local-dir models

# W8A16
.venv/bin/hf download shallowdream204/EdgeAR --include 'EdgeAR-14B-64x-W8A16/*' --local-dir models

# W4A16 (used in the examples below)
.venv/bin/hf download shallowdream204/EdgeAR --include 'EdgeAR-14B-64x-W4A16/*' --local-dir models
```

## Launch the Web Interface

```bash
CUDA_VISIBLE_DEVICES=0 \
EDGEAR_MODEL_PATH=models/EdgeAR-14B-64x-W4A16 \
bash run_app.sh
```

Open `http://localhost:7860` in your browser. To create a public access link, prefix the command with `GRADIO_SHARE=1`.

## Command-Line Generation

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python infer.py \
  --model-dir models/EdgeAR-14B-64x-W4A16 \
  --prompt "A red panda sitting on a mossy tree branch in a lush forest." \
  --sampler euler --steps 20 --cfg 5.0 --seed 42 \
  --width 1024 --height 1024 --output outputs/example.png
```

Change the model path to use BF16, W8A16, or W4A16. Images and generation parameters are saved to `outputs/`.

```bash
.venv/bin/python infer.py --help
```
