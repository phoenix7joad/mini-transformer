# mini-transformer

This is a learning implementation of the main parts of the Transformer from "Attention Is All You Need" (Vaswani et al., 2017), written in PyTorch. The parts are assembled into a small language model that reads Shakespeare one character at a time and predicts the next character. The attention code, the positional encoding and the block are written from the paper's equations, without `nn.Transformer` or `nn.MultiheadAttention`. PyTorch supplies the linear layers, layer normalisation, the Adam optimiser and automatic differentiation.

The paper's own model has an encoder and a decoder and translates between languages. This project has only the decoder side, without the attention layer that reads the encoder's output, so it does not reproduce the paper's translation results.

## What is implemented

All of these are in `minitransformer/model.py`.

1. Scaled dot-product attention computes `softmax(QK^T / sqrt(d_k)) V`, which is equation 1 of the paper. Q, K and V are the query, key and value matrices, and d_k is the length of one key vector.
2. Multi-head attention runs four attentions in parallel on vectors of length 32, joins their outputs and applies a final linear layer.
3. The causal mask sets the score of every later character to minus infinity before the softmax, so a prediction can only use the characters up to its own position.
4. The sinusoidal positional encoding adds sine and cosine values to each character's vector so that the model can tell positions apart.
5. The Transformer block contains masked multi-head attention and a two-layer feed-forward network with ReLU. Each of the two is followed by dropout, a residual connection (the input is added back to the output) and layer normalisation, in the paper's order.
6. The decoder-only model stacks four blocks. It uses one matrix both to turn characters into vectors and to score the next character, as in section 3.4 of the paper.

Training uses the paper's Adam settings and its learning-rate schedule, which rises for a number of warm-up steps and then falls.

| | This project | Paper's base model |
|---|---|---|
| Blocks | 4 | 6 encoder and 6 decoder |
| Vector length (d_model) | 128 | 512 |
| Heads | 4 | 8 |
| Feed-forward width | 512 | 2048 |
| Parameters | 799,360 | about 65 million |
| Warm-up steps | 400 | 4,000 |

## Training result

The text is Tiny Shakespeare, 1,115,394 characters from Shakespeare's plays. The first 90% is used for training and the last 10% for validation, which means it is only used to measure the model. The loss is the average of minus the natural logarithm of the probability given to the correct next character, so lower is better.

| Predictor | Validation loss |
|---|---|
| Equal probability for all 65 characters | 4.174 |
| Table of how often each character follows another | 2.482 |
| This model after 1,000 steps | 1.888 |
| This model after 5,000 steps | 1.609 |

The table of character pairs sees only the current character, while the model sees up to 64 characters. This is from one training run, which took 7.5 minutes on a 4-core CPU without a GPU. The full log is in `results/train_log.txt`.

This is the start of what the trained model writes after the prompt `ROMEO:`. It is the unedited output of `python -m minitransformer.generate`, cut to the first lines.

```
ROMEO:
Thou must kiss the field and good wounds,
The true of thy hount; here hath the seemers:
These is strate, your wakes majesty and forfend; my father?

AUTOLYCUS:
'Tis be the grace contrance the crown:
How to faith and love,--Indeed your scounds free this
still the time set in be them for the rather
```

The model has learned the layout of a play, the speaker names in capitals and many common words. Some of the words do not exist and the sentences do not make sense.

## Changing one part at a time

`compare.py` trains the full model and three versions with one part changed, for 1,000 steps each and with three random seeds. The table shows the mean validation loss and the range over the seeds.

| Version | Mean loss | Lowest | Highest |
|---|---|---|---|
| Full model | 1.873 | 1.863 | 1.891 |
| One head of length 128 in place of four of length 32 | 1.867 | 1.863 | 1.873 |
| No division by sqrt(d_k) | 2.523 | 2.480 | 2.590 |
| No positional encoding | 1.971 | 1.962 | 1.986 |

Leaving out the division by sqrt(d_k) had the largest effect. That version did no better than the table of character pairs, which scores 2.482. The paper's explanation for the division is that large dot products push the softmax into a region where its gradients are very small. This project measured only the effect on the loss and did not check that explanation.

Without the positional encoding the loss was higher in every run, but the model still learned. The causal mask gives it some information about order, because each position sees a different number of characters.

One head did as well as four here, since the ranges overlap. The paper found one head worse than eight on translation with a much larger model, and this comparison is too small to say anything about that result.

## What the attention heads look at

The picture shows the attention weights in the first block for the text "Speak, speak.". Each row is one character, and the colours in the row show how much weight it gives to itself and to each earlier character. The upper right half is empty because of the causal mask.

![Attention weights of the four heads in the first block](results/attention.png)

Head 3 mostly looks at the previous character. Over 300 validation windows of 64 characters it puts 0.82 of its weight there on average, compared with 0.40, 0.45 and 0.23 for heads 1, 2 and 4. Nothing in the code assigns this role to it, and another training run may distribute the roles differently.

## Tests

`pytest` runs 14 tests, which take a few seconds. They check that

1. attention gives the same numbers as a small example calculated by hand,
2. attention and multi-head attention give the same output as PyTorch's own versions when both use the same weights,
3. the positional encoding matches the paper's formula at several positions,
4. changing later characters does not change earlier predictions,
5. in a one-block model, swapping two earlier characters changes the last prediction only when the positional encoding is on,
6. the model can memorise one small batch, which shows that the gradients reach the weights and training works.

The remaining tests cover the data windows, the learning-rate schedule, text generation and the input checks.

```
..............                                                           [100%]
14 passed in 3.80s
```

## Running it

It needs Python 3.10 or newer and runs on a CPU. The trained model is included, so text can be generated without training first.

```
pip install -r requirements.txt
python -m pytest
python -m minitransformer.generate --prompt "JULIET:" --length 300
python -m minitransformer.plot_attention --layer 1
python -m minitransformer.train        # 7.5 minutes on 4 CPU cores, replaces results/model.pt
python -m minitransformer.compare      # 15 minutes on 4 CPU cores
```

## Limitations

1. The model works on single characters and sees at most 64 of them, so it cannot follow anything longer than a sentence or two.
2. The settings were chosen to train quickly on a CPU and were not tuned.
3. The comparison uses short training runs of a small model on one text, so its results may not hold for larger models.

## Sources

Vaswani et al., "Attention Is All You Need", 2017, https://arxiv.org/abs/1706.03762. The text file comes from Andrej Karpathy's char-rnn repository, and `data/SOURCE.md` gives its address.
