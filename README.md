# Project 38: Attention Mechanism Implementation

This project implements a custom **Bahdanau (Additive) Attention** mechanism in TensorFlow 2 and integrates it into a Sequence-to-Sequence (Seq2Seq) model. The model is trained on a **sequence reversal** task to demonstrate and visualize semantic alignments.

---

## Theoretical Overview

### The Bottleneck Problem in Encoder-Decoder Models
In traditional Seq2Seq architectures, the encoder compresses the entire input sequence into a single fixed-size context vector ($h_T$). When the sequence is long, this creates a major bottleneck, as the model forgets early information.

### The Attention Mechanism
Attention addresses this bottleneck by allowing the decoder to "look back" at all encoder hidden states at each step of decoding. Instead of using a single static context vector, the decoder computes a dynamic **weighted context vector** based on the similarity between the current decoder state (query) and all encoder hidden states (keys/values).

### Bahdanau (Additive) Attention Formulas
For a decoder query ($q_{t-1}$) and encoder hidden states ($h_s$):
1. **Alignment Scores ($e_{ts}$)**: Measures how well the inputs around position $s$ align with the output at position $t$:
   $$e_{ts} = v_a^T \tanh(W_a q_{t-1} + U_a h_s)$$
2. **Attention Weights ($\alpha_{ts}$)**: Normalized scores using Softmax over the source sequence length:
   $$\alpha_{ts} = \frac{\exp(e_{ts})}{\sum_k \exp(e_{tk})}$$
3. **Context Vector ($c_t$)**: Weighted sum of the encoder hidden states:
   $$c_t = \sum_s \alpha_{ts} h_s$$
4. **Attention Output**: The context vector is concatenated with the decoder hidden state to make the final prediction.

---

## Sequence Reversal Task
To visualize the alignment weights:
*   **Input Sequence**: `[A, B, C, D, E]`
*   **Target Sequence**: `[E, D, C, B, A]`
*   **Expected Attention Pattern**: At step 1, the decoder outputting `E` should focus heavily on input position 5 (`E`). At step 2 (outputting `D`), it should focus on input position 4 (`D`).
*   **Visualization**: Plotting the attention weights matrix ($\alpha \in \mathbb{R}^{\text{target\_len} \times \text{source\_len}}$) produces a distinct **diagonal line** (from bottom-left to top-right), verifying that the custom attention layer has successfully learned the reverse temporal alignment.

---

## How to Run

### 1. Execute the Pipeline
Run the script to train the model and generate the alignment plots:
```powershell
python main.py
```

### 2. Output
*   **Console Logs**: Custom step losses and batch convergence outputs during training.
*   **Visualization Panel (`attention_mechanism_results.png`)**: A visual figure containing:
    *   Training loss curve showing model convergence.
    *   Two 2D heatmaps displaying the learned attention weights matrix for sample test sequence reversals.

![Attention Results Map](attention_mechanism_results.png)
