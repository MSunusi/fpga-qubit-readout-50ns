# Reading a qubit in 50 nanoseconds

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MSunusi/fpga-qubit-readout-50ns/blob/main/notebooks/qubit_readout.ipynb)

Tiny quantized neural networks that decide whether a superconducting qubit is in |0⟩ or |1⟩, designed to run on an FPGA in **50 ns or less**.

**Result:** our recommended design matches the baseline's fidelity (0.9610 vs 0.9605 on the test set) in **35 ns**, using **32,833 LUTs instead of 110,245** (about 30%) and no DSP blocks.

> Latency and resource figures are Vitis HLS C-synthesis estimates, not measurements on a board.

## How it works

### 1. The signal leaves the fridge

The qubit sits at 10 mK. A ~7 GHz pulse travels down to the readout resonator beside it, and the echo comes back up through two amplifiers to the control board.

![Animation: readout pulse going down a dilution refrigerator and the echo returning, next to light crossing a 15 m room in 50 ns](assets/01-fridge-signal-path.gif)

The 50 ns limit in this project is for the **FPGA's decision**, from its inputs to the answer. Recording the signal takes longer: the window we use is 1.3 µs. A fast decision matters because error correction has to react before the qubit changes.

### 2. The echo carries the answer

We never look at the qubit directly. Its state shifts the resonator's frequency slightly, so the echo returns with a different phase for |0⟩ and |1⟩. A mixer turns that phase into two numbers, I and Q.

![Animation: echoes for qubit states 0 and 1 returning with different phases, and the phase curve against probe frequency](assets/02-phase-shifted-echo.gif)

### 3. The FPGA sees 800 noisy numbers

One measurement (a "shot") is 400 time steps × (I, Q) = 800 integers. In a single shot the noise hides the difference. Averaged over the window, the shots separate into two clouds.

![Animation: noisy single shots, each averaged to one point, building up two clouds in the I-Q plane](assets/03-iq-shots-to-clouds.gif)

*The animations are illustrations with simulated data. The results below use real measurements.*

Some |1⟩ qubits decay to |0⟩ during the readout and end up in the wrong cloud. No classifier can fully undo that, which is why every good design levels off near 96%.

## The recommended model

A qubit that decays halfway through looks like |1⟩ early and |0⟩ late. So the network reads the early, middle and late parts of the window separately, then combines them.

```mermaid
flowchart LR
    A["800 inputs<br/>400 steps × (I, Q)"] --> B["Average every<br/>8 steps → 100"]
    B --> C["Early<br/>32 → 8"]
    B --> D["Middle<br/>34 → 8"]
    B --> E["Late<br/>34 → 8"]
    C --> F["Combine<br/>24 → 8 → 1"]
    D --> F
    E --> F
    F --> G["Above threshold?<br/>|1⟩ or |0⟩"]
```

- **4-bit weights and 8-bit activations** keep the multiplications small enough to build from LUTs.
- **Power-of-two scales** make the hardware version give exactly the same outputs as PyTorch. With default floating-point scales, our residual model agreed on only 42–58% of decisions.
- **One masked layer** implements the three branches, because hls4ml could not convert the slicing version.

## Results

| Design | Weights | Latency | LUTs | Fidelity (validation) | Fidelity (test) |
|---|---|---|---|---|---|
| Baseline 800-4-2 | ternary | 6 cycles, 30 ns | 110,245 | 0.9600 | 0.9605 |
| Deep 100-12-8-4-1 | ternary | 9 cycles, 45 ns | **26,603** | 0.9605 | – |
| Wide 100-24-12-1 | ternary | 7 cycles, 35 ns | 40,175 | 0.9607 | – |
| **Multibranch (recommended)** | 4-bit | 7 cycles, 35 ns | 32,833 | 0.9608 | **0.9610** |
| Residual | 4-bit | 10 cycles, 50 ns | 33,751 | 0.9606 | 0.9604 |
| Compact 100-16-8-1 | 4-bit | 8 cycles, 40 ns | 51,270 | 0.9609 | 0.9607 |
| *Budget* | | *10 cycles, 50 ns* | *165,368* | | |

All designs use 0 DSPs and accept a new shot every clock cycle (II = 1, 5 ns clock). Validation fidelity is on 50,000 shots (100,000 for the baseline); test fidelity is on 100,000 shots.

![Left: fidelity against synthesized LUTs for six designs. Right: latency of each design against the 50 ns budget](assets/tradeoff-front.png)

**What we learned**

- **The networks match the baseline; we don't claim they beat it.** The differences are about the size of the noise (±0.0006 on the test set).
- **Latency runs out before LUTs.** Each extra layer costs roughly 1–2 cycles, and the five-layer residual model lands exactly on 50 ns.
- **Averaging the input saves a lot of hardware.** Going from 800 to 100 inputs cost no fidelity and cut LUTs by 2–4×.
- **Shortening the window hurts.** Half the window drops fidelity to 0.936.

## Run it

1. Open the notebook with the **Colab** badge above and choose a GPU runtime.
2. Run the cells in order. The first cell installs Brevitas and hls4ml and fetches the course's helper code.
3. The dataset (about 1.4 GB) downloads automatically.

The saved outputs are in [`notebooks/qubit_readout.ipynb`](notebooks/qubit_readout.ipynb), so you can read everything without running it. Retraining changes the last digits slightly. FPGA synthesis was run separately by the course instructors and is not part of the notebook.

| Notebook section | What it covers |
|---|---|
| 1 | The hardware budget and a first look at the data |
| 2 | Every candidate design, costed before training |
| 3 | Training, quantization and the trade-off between fidelity and cost |
| 4 | Predicted against synthesized hardware cost, and the final test |
| 5 | What didn't work and what we would try next |

## Limitations

- Synthesis targeted a Xilinx Alveo U250 part (`xcu250`), not the RFSoC board that recorded the data.
- The 8× averaging is counted as preprocessing. A real system would still need hardware for it.
- The data comes from one qubit, and we trained only two or three seeds per design.

## Team

Capstone project for the AIMS *Edge ML for Science* course.

- **Sunusi Muhammad**: readout physics, reference papers, model design
- **Theodore Omeche**: model design, training and quantization, evaluation, cost model, synthesis rounds, notebook
- **Alimi Gankou**: FPGA budget and design limits, model design
- **Paul Loukouma**: predictions against synthesis, limitations and future work, model design

## References

- G. Di Guglielmo et al., *End-to-end workflow for machine learning-based qubit readout with QICK and hls4ml*, [arXiv:2501.14663](https://arxiv.org/abs/2501.14663) (2025)
- Dataset: [Zenodo 14427490](https://zenodo.org/records/14427490), CC BY 4.0
- Course code used by the notebook: [aims-fastml-labs](https://github.com/SagarA17/aims-fastml-labs)
- Tools: [hls4ml](https://github.com/fastmachinelearning/hls4ml), [Brevitas](https://github.com/Xilinx/brevitas)
