# Building GPT

A character-level GPT written in PyTorch and trained on Tiny Shakespeare. I built it to understand how transformers work, following Andrej Karpathy's [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) video.

## How it works

The model reads up to 256 characters and predicts the next one. Repeating that prediction generates new Shakespeare-like text.

`v2.py` contains the whole thing: embeddings, masked multi-head self-attention, feed-forward layers, the training loop and text generation.

| Setting | Value |
| --- | --- |
| Parameters | ~10.8 million |
| Layers / heads | 6 / 6 |
| Embedding size | 384 |
| Context length | 256 characters |
| Training steps | 5,000 |

## Results

Trained on [an RTX 3080] in [20-30 minutes].

| Train loss | Validation loss |
| --- | --- |
| [1.1104] | [1.4771] |

Sample output:

```text
My royal next brother's base.
My dearer will not threat our large and them;
And so wear his hands, as he swears me with him.
Sometime rescued proof what I was beard;
Which, which with triumphant these arms of kinsmen, More bring from this pawn and with them, My loving father. And traitor through them, and scar?
```

## Run it yourself

You need Python 3.10 or later, and ideally an NVIDIA GPU.

```bash
git clone https://github.com/[username]/[repo-name].git
cd [repo-name]
python -m venv .venv

# Activate on Windows
.venv\Scripts\activate
# Activate on macOS / Linux
source .venv/bin/activate

# With an NVIDIA GPU (Windows / Linux)
pip install torch numpy --index-url https://download.pytorch.org/whl/cu130
# Without one
pip install torch numpy

python v2.py
```

This trains the model, saves the weights to `gpt.pt` and prints a 500-character sample.

## What I learned

- **How the pieces fit together.** I already learned the theory behind transformers, but building one made the "Attention Is All You Need" diagram click. Each block takes the previous block's output and refines it, with attention gathering context and the feed-forward layer processing it.
- **Multi-head attention took the most care.** The idea is simple, but the implementation means keeping track of tensor shapes as the embedding is split across heads and joined back together.
- **What's next.** I'd like to build a small model I can chat with. One real use case I can think of is designing an assistant that can answer questions about my experience.

## Credits

- [Andrej Karpathy](https://github.com/karpathy) for the video and the Tiny Shakespeare dataset
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017)
