
# Transformer from Scratch 🦐

A complete implementation of the Transformer model from "Attention Is All You Need" (Vaswani et al., 2017) using PyTorch.

## Features

- ✅ Full Transformer encoder-decoder architecture
- ✅ Multi-head attention with scaled dot-product
- ✅ Positional encoding using sine/cosine functions
- ✅ Layer normalization and residual connections
- ✅ Position-wise feed-forward networks
- ✅ Masking for padding and future tokens
- ✅ Complete with example usage

## Installation

```bash
pip install torch
```

## Usage

```python
import torch
from transformer import Transformer, count_parameters

# Initialize model
src_vocab_size = 10000
tgt_vocab_size = 10000

model = Transformer(
    src_vocab_size=src_vocab_size,
    tgt_vocab_size=tgt_vocab_size,
    d_model=512,
    num_heads=8,
    num_layers=6,
    d_ff=2048,
    dropout=0.1
)

print(f"Model has {count_parameters(model):,} parameters")

# Forward pass
batch_size = 32
src_len = 10
tgt_len = 15

src = torch.randint(0, src_vocab_size, (batch_size, src_len))
tgt = torch.randint(0, tgt_vocab_size, (batch_size, tgt_len))

output, attention_weights = model(src, tgt)
print(f"Output shape: {output.shape}")
```

## Model Architecture

```
Transformer(
  (src_embedding): Embedding(src_vocab_size, d_model)
  (tgt_embedding): Embedding(tgt_vocab_size, d_model)
  (src_pos_encoding): PositionalEncoding()
  (tgt_pos_encoding): PositionalEncoding()
  (encoder_layers): ModuleList(
    (0-5): 6 x EncoderLayer(
      (self_attn): MultiHeadAttention()
      (feed_forward): PositionWiseFeedForward()
      (norm1, norm2): LayerNorm()
    )
  )
  (decoder_layers): ModuleList(
    (0-5): 6 x DecoderLayer(
      (self_attn): MultiHeadAttention()
      (cross_attn): MultiHeadAttention()
      (feed_forward): PositionWiseFeedForward()
      (norm1, norm2, norm3): LayerNorm()
    )
  )
  (fc): Linear(d_model, tgt_vocab_size)
)
```

## Citation

```bibtex
@inproceedings{vaswani2017attention,
  title={Attention is all you need},
  author={Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N and Kaiser, {\L}ukasz and Polosukhin, Illia},
  booktitle={Advances in neural information processing systems},
  pages={5998--6008},
  year={2017}
}
```

## License

MIT

