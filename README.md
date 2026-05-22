# CustomTransformer

A GPT-style character-level language model built from scratch in PyTorch. Implements the full transformer stack — multi-head self-attention, feed-forward blocks, residual connections, and layer norm — trained autoregressively on a raw text file.

## Architecture

| Hyperparameter | Value |
|---|---|
| Embedding dim (`n_embd`) | 256 |
| Attention heads (`n_head`) | 4 |
| Transformer blocks (`n_layer`) | 4 |
| Context window (`block_size`) | 128 |
| Batch size | 32 |
| Learning rate | 3e-4 |
| Training steps | 20,000 |

Each block follows the pre-norm transformer pattern:
```
x = x + MultiHeadAttention(LayerNorm(x))
x = x + FeedForward(LayerNorm(x))
```

The attention mechanism uses scaled dot-product attention with causal masking (lower-triangular) so the model can only attend to past tokens.

## Requirements

```bash
pip install torch tqdm psutil
```

Apple Silicon (MPS) is automatically detected and used. Falls back to CPU otherwise.

## Usage

### Training

Put your training text in `data.txt`, then run:

```bash
python miniLLM.py
```

Training will:
- Build a character-level vocabulary from `data.txt`
- Train for 20,000 steps with checkpointing every 1,000 steps
- Display live loss, CPU usage, RAM usage, and ETA via a progress bar
- Save `model_final.pth` when done
- Drop into an interactive generation loop after training

### Resume from Checkpoint

Training automatically resumes if `checkpoint.pth` exists in the directory:

```bash
# Just re-run the same command — it detects and loads the checkpoint
python miniLLM.py
```

### Interactive Generation

After training completes, the script enters an interactive REPL:

```
You: Once upon a time
Model: Once upon a time there was a king who...

You: exit
```

Type `exit` or `quit` to stop.

## Files

| File | Description |
|---|---|
| `miniLLM.py` | Full model definition, training loop, and inference |
| `data.txt` | Training corpus (character-level, any plain text) |
| `checkpoint.pth` | Mid-training checkpoint (auto-saved every 1k steps) |
| `model_final.pth` | Final trained weights |

## How It Works

1. **Tokenization** — Characters are mapped to integers. No BPE or subword tokenization; every unique character in `data.txt` becomes a token.
2. **Embedding** — Token embeddings + learned positional embeddings are summed.
3. **Transformer blocks** — 4 stacked blocks of multi-head causal self-attention + feed-forward (4× expansion with ReLU).
4. **Language modeling head** — Linear projection from embedding dim to vocab size, trained with cross-entropy loss.
5. **Generation** — Autoregressive sampling via `torch.multinomial` over the softmax distribution at each step.
