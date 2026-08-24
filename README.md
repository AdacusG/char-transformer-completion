# Character Transformer Completion

This project trains a character-level, GPT-style decoder-only Transformer to
complete capitalization sequences. The included workflow generates data,
prepares it for training, and trains the model.

This project features an end-to-end pipeline—from synthetic sequence generation and binary tokenization to autoregressive transformer training with live metrics logging.

## Features

* **Autoregressive Transformer Architecture:** Causal masked multi-head self-attention with pre-layer normalization (`norm_first=True`) and positional embeddings.
* **Empirical FLOP Accounting:** Tracks exact theoretical floating-point operations (FLOPs/TFLOPs) per step across attention maps, FFN projections, and language model heads.
* **Sequence-Level Decoded Accuracy:** Evaluates true string completion equality by filtering token masks (`ignore_index=-100`) and decoding output sequences directly via vocabulary mapping.
* **Robust Training Controls:** Features early stopping, configurable patience, and a minimum epoch threshold buffer (`min_epochs`) to accommodate delayed generalization (grokking).
* **Optimized Data Pipeline:** Encodes character streams into raw `uint16` binary buffers for memory-efficient loading during training runs.

## Requirements

- Python 3.9 or newer
- NumPy
- PyTorch
- Matplotlib (optional; used to create the loss chart)

Create and activate a virtual environment, then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy torch matplotlib
```

For a CUDA-enabled installation, follow the appropriate PyTorch installation
command for your CUDA version at [pytorch.org](https://pytorch.org/get-started/locally/).

## Run the workflow

Run all commands from the project root.

### 1. Generate a dataset

`gen_data.py` writes random lowercase strings and their uppercase equivalents
to `input.txt`, one sequence per line in the format `input=OUTPUT`.

```bash
python gen_data.py
```

The default command generates 1,000 lines with a maximum input length of 3
using the full lowercase alphabet. Optional positional arguments are:

```bash
python gen_data.py [max_length] [charset_size] [num_lines]
```

For example:

```bash
python gen_data.py 5 10 5000
```

### 2. Prepare the data

Split `input.txt` into training and validation data and create the character
vocabulary:

```bash
python prepare.py
```

This creates the following files in `data/`:

- `train.bin` - encoded training sequences
- `val.bin` - encoded validation sequences
- `meta.pkl` - vocabulary metadata

Use a different input file, output directory, or split when needed:

```bash
python prepare.py path/to/input.txt --out-dir data --train-split 0.9
```

### 3. Train the model

Train with the default configuration:

```bash
python train.py
```

The script automatically uses CUDA when available; otherwise it uses the CPU.
Useful overrides include:

```bash
python train.py \
	--data-dir data \
	--out-dir output \
	--device cpu \
	--epochs 100 \
	--batch-size 32
```

The main command-line defaults are 4 Transformer layers, 4 attention heads,
128-dimensional embeddings, 32 samples per batch, and 100 maximum epochs.
Training can stop early when validation accuracy reaches 99% or patience is
exhausted after the minimum epoch count.

Training writes these files to `output/`:

- `completion_model.pth` - trained model weights
- `metrics.csv` - periodic training metrics and FLOP estimates
- `loss_chart.png` - training and validation loss plot, when Matplotlib is installed

## Command help

Each program provides more CLI information:

```bash
python gen_data.py --help
python prepare.py --help
python train.py --help
```
