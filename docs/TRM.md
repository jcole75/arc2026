# Context: The Tiny Recurrent Model (TRM) & MicroTrellis Project

## 1\. Architectural Definition

The **Tiny Recurrent Model (TRM)** is a sequence modeling architecture based on **Trellis Networks**. It leverages the "Equivalence Principle" to bridge high-throughput training and low-latency inference.

  * **Core Principle:** A deep, weight-tied Temporal Convolutional Network (TCN) with specific connectivity is mathematically isomorphic to a Deep Recurrent Neural Network (RNN).
  * **Training Topology:** Deep 1D Convolutional Network (Parallelizable, $O(1)$ sequential ops).
  * **Inference Topology:** Recurrent State Machine (Sequential, $O(1)$ memory).
  * **Key Innovations:**
    1.  **Weight Tying:** $W^{(1)} = W^{(2)} = \dots = W^{(L)}$. Decouples parameter count from depth/receptive field.
    2.  **Input Injection:** Input $x_t$ is projected and added to *every* layer, stabilizing gradients across massive depths (50-100 layers).

## 2\. Mathematical Formulation

### The Trellis Update Rule

For layer $l$ and time $t$:

$$h^{(l)}_t = \sigma \left( \mathcal{N} \left( W_{temp} h^{(l)}_{t-1} + W_{spatial} h^{(l-1)}_t + W_{inj} x_t \right) \right)$$

Where:

  * $W_{temp}$: Temporal weight (recurrence).
  * $W_{spatial}$: Spatial weight (from layer below).
  * $W_{inj}$: Input projection weight (global injection).
  * $\mathcal{N}$: Normalization (GroupNorm in training).
  * $\sigma$: Activation (Silu/HardSwish).
  * **Constraint:** Weights $W$ are identical for all $l \in \{1 \dots L\}$.

## 3\. Training Implementation (Python/PyTorch)

### 3.1 Structural Requirements

  * **Kernel:** 1D Convolution with kernel size 2 (spanning $t, t-1$). Causal padding.
  * **Depth:** High (e.g., $L=50+$).
  * **QAT Constraint:** FakeQuantization modules must use **Global Scale Estimation**. The scale factors for layer $i$ must match layer $j$ to support hardware weight tying.

### 3.2 Reference Pattern (PyTorch)

```python
class TrellisCell(nn.Module):
    def __init__(self, channels, input_dim):
        # Shared weights for all layers
        self.conv = nn.Conv1d(channels, channels, kernel_size=2, padding=1)
        self.input_proj = nn.Linear(input_dim, channels)
        self.norm = nn.GroupNorm(4, channels)

    def forward(self, h_prev_layer, x_input_embedded):
        # 1. Causal Conv (Mix history t-1 and spatial t)
        h_conv = self.conv(h_prev_layer)[:, :, :-1] 
        # 2. Input Injection (Add global input)
        h_comb = h_conv + x_input_embedded
        # 3. Residual + Silu
        return h_prev_layer + F.silu(self.norm(h_comb))

class TinyTRM(nn.Module):
    def forward(self, x):
        x_emb = self.embedding(x)
        h = x_emb # Layer 0
        # Iterate Depth (Simulates Time in RNN view)
        for i in range(self.layers):
            h = self.shared_cell(h, x_emb)
        return self.classifier(h.mean(dim=2))
```

### 3.3 Training Strategy

  * **Auxiliary Losses:** Attach linear classifiers at depths $L=\{25, 50, 75\}$ to force intermediate representation learning (enables dynamic compute).
  * **Depth Curriculum:** Warmup with small $L$, grow $L$ progressively, end with Stochastic Depth sampling.
  * **Data Augmentation:** Time Masking (forcing historical dependence) + Background Noise (leveraging Input Injection for denoising).

## 4\. Inference Implementation (C++ / Bare Metal)

### 4.1 Memory Model

  * **Allocation:** Static Arena / No `malloc`.
  * **State Buffers:**
      * `HistoryBuffer`: Stores $h^{(l)}_{t-1}$ for all $l$. Size: $L \times C$.
      * `ScratchBuffer`: Minimal size ($2 \times C$) for ping-pong calculation of current layer.
  * **In-Place Update Optimization:** Update `HistoryBuffer` sequentially $l=0 \dots L$. Since layer $l$ only needs $h^{(l)}_{t-1}$ (which is overwritten) and $h^{(l-1)}_t$ (which is already computed), updates can be done in-place to save RAM.

### 4.2 Optimization Logic

1.  **Pre-calculation:** Compute $I_t = W_{inj} \times x_t$ *once* per timestep. Add vector $I_t$ inside the layer loop.
2.  **Instruction Set:** Use CMSIS-NN / `__SMLAD` (SIMD).
3.  **Loop Structure:**
    ```cpp
    // Pseudo-code for one timestep
    Vec PreCalc_Injection = W_inj * input;

    for (int l = 0; l < LAYERS; l++) {
        // Load weights (Kept in registers if possible)
        // Load History[l] (State from t-1)
        // Load Input from Layer Below (Prev iteration result)
        
        Accumulator = Bias + 
                      (History[l] * W_temp) + 
                      (LowerLayer * W_spatial) + 
                      PreCalc_Injection;
        
        History[l] = QuantizeAndActivate(Accumulator);
    }
    ```

### 4.3 Robustness Measures

  * **DC Removal:** Pre-processing must subtract mean to prevent fixed-point drift.
  * **Symmetric Quantization:** Force Zero Point = 0 for recurrent weights.
  * **Echo Cancellation:** Explicit `State_Reset()` if input energy \< threshold for \> 500ms.

## 5\. Constraints & Requirements (Project MicroTrellis)

### 5.1 Hardware Targets

  * **Device:** Cortex-M4 / Cortex-M7.
  * **Flash (ROM):** \< 40KB (Weights + Code).
  * **RAM:** \< 10KB (State Buffers).
  * **Latency:** \< 10ms per 30ms frame (64MHz Clock).

### 5.2 Interface

  * **Input:** 16kHz Mono PCM -\> Log-Mel Spectrogram (32 bins).
  * **Data Types:** Int8/Int16 weights, Int32 accumulators.
  * **Activation:** `HardSwish` (integer approximation).

### 5.3 Verification

  * **Golden Vector:** C++ inference output must match Python QAT output bit-exact. verification requires Python to simulate DSP rounding behavior.