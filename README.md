# FPGA-Based Neural Network Accelerator for MNIST Handwritten Digit Recognition

**Group members:**

- Pankaj Singh Rawat ([@Pankaj-Singh-Rawat](https://github.com/Pankaj-Singh-Rawat))
- Harsh Sharma
- Shubh Verma
- Aditya Kumar

**University name:** GLA University

**Project description:** This project implements a complete hardware accelerator for handwritten digit (0-9) recognition on an FPGA. A fully connected neural network (784 → 128 → 64 → 10) is trained on the MNIST dataset in PyTorch, quantized to 8-bit integers, exported as `.hex` memory files, and executed by hand-written Verilog (MAC units, activation logic, layer engines, argmax decision unit, and a top-level controller). The design is verified in simulation against a bit-exact Python model and then deployed on a **PYNQ-Z2 (Zynq-7020)** board, where the predicted digit is shown on the board's LEDs.

---

## Table of contents

1. [Highlights](#highlights)
2. [Project status](#project-status)
3. [System overview](#system-overview)
4. [Neural network and quantization](#neural-network-and-quantization)
5. [Hardware design](#hardware-design)
6. [Verification](#verification)
7. [FPGA implementation results](#fpga-implementation-results)
8. [Hardware demo on PYNQ-Z2](#hardware-demo-on-pynq-z2)
9. [Architecture exploration](#architecture-exploration)
10. [Repository structure](#repository-structure)
11. [How to reproduce](#how-to-reproduce)
12. [Problems found and fixed](#problems-found-and-fixed)
13. [Limitations and future work](#limitations-and-future-work)
14. [Tools and versions](#tools-and-versions)
15. [References](#references)
16. [License and acknowledgements](#license-and-acknowledgements)

---

## Highlights

- End-to-end flow: **PyTorch training → INT8 quantization → hex export → Verilog RTL → Vivado simulation and synthesis → programmed FPGA board**.
- **98.09%** float accuracy and **98.11%** INT8 accuracy on all 10,000 MNIST test images (no loss from quantization).
- A Python integer model that is **bit-exact** with the hardware: layer outputs and final scores match the RTL simulation value for value.
- Whole network runs in **109,597 clock cycles** per image (about 1.37 ms at 80 MHz).
- Verified in simulation on 10 test images (10/10 correct), and verified on the physical board for 4 stored test images.
- Compact: the original synthesis (Artix-7) used **666 LUTs, 357 flip-flops, 36 Block RAM tiles, 0 DSP**.

## Project status

The project has 9 phases.

| Phase | Description | Status |
|---|---|---|
| 1 | Model training (baseline neural network on MNIST) | Done |
| 2 | Model quantization (32-bit float to 8-bit signed integers) | Done |
| 3 | Parameter export (weights and biases to `.hex`) | Done |
| 4 | MAC unit design and simulation | Done |
| 5 | Activation function (bias, ReLU, scaling) | Done |
| 6 | Layer engine and argmax predictor (FSM controllers) | Done |
| 7 | Top-level integration (`nn_top`) | Done |
| 8 | Hardware synthesis and implementation in Vivado (LUT, FF, DSP, BRAM) | Done |
| 9 | On-chip deployment | LED demo on PYNQ-Z2 done. Live input of drawn digits over UART: planned |

## System overview

```mermaid
flowchart LR
    IMG["Image RAM<br/>784 x 8-bit"] --> L1["Layer 1 engine<br/>784 → 128<br/>ReLU, shift 11"]
    L1 --> R1["Activation RAM<br/>128 x 8-bit"]
    R1 --> L2["Layer 2 engine<br/>128 → 64<br/>ReLU, shift 8"]
    L2 --> R2["Activation RAM<br/>64 x 8-bit"]
    R2 --> L3["Layer 3 engine<br/>64 → 10<br/>raw 32-bit scores"]
    L3 --> AM["Argmax unit"]
    AM --> OUT["Predicted digit 0-9"]
```

Each layer engine processes one neuron at a time: it streams the input values and the matching weights from memory into a multiply-accumulate (MAC) unit, adds the bias, applies ReLU, scales the result down with a right shift, clamps it to 0-127, and writes it to the next layer's input RAM. The last layer keeps the full signed 32-bit score, because argmax needs the exact values.

## Neural network and quantization

### Model

| Item | Value |
|---|---|
| Dataset | MNIST, 60,000 training and 10,000 test images (28 x 28 grayscale) |
| Architecture | 784 → 128 → 64 → 10, ReLU on both hidden layers |
| Parameters | 109,386 |
| Training | Adam (learning rate 1e-3, weight decay 1e-5), cosine learning-rate schedule, 25 epochs, batch size 128 |
| Regularization | Dropout 0.2 and 0.1 on the hidden layers |
| Augmentation | Random rotation up to 12 degrees, translation up to 12%, scale 0.9 to 1.1 (helps with hand-drawn digits) |
| Input | Raw pixels in [0, 1], no mean/std normalization (the hardware sees pixel values 0-255) |
| Float test accuracy | 98.09% |
| INT8 test accuracy | 98.11% |

### Hardware number format

| Quantity | Format |
|---|---|
| Input pixels | Unsigned 8-bit, 0 to 255 |
| Weights | Signed 8-bit, symmetric per layer, range -127 to 127 |
| Hidden activations | Unsigned, 0 to 127 |
| Accumulator | Signed 32-bit |
| Biases | Signed 32-bit, stored in accumulator scale (8 hex digits) |
| Layer 3 output | Raw signed 32-bit score, no ReLU, shift or clamp |

### Scale derivation

For layer `i`, with weight scale `sw = 127 / max|W|` and input scale `A` (255 for the pixels):

- Accumulator scale: `S = sw * A`
- Quantized bias: `bias_q = round(b * S)` (so it can be added directly to the accumulator)
- Hidden output: `out = min( ReLU(acc + bias_q) >> SHIFT , 127 )`
- Scale of the next layer's input: `A_next = S / 2^SHIFT`

`SHIFT` for each hidden layer is chosen automatically from 10,000 training images as the smallest right shift that brings the 99.9th percentile of the activations under 127. For this model the shifts are **11** (layer 1) and **8** (layer 2). A fixed shift of 8 would have saturated almost every layer 1 activation.

### Exported files

| File | Lines | Contents |
|---|---|---|
| `w1.hex`, `b1.hex` | 100,352 / 128 | Layer 1 weights (row-major `[neuron][pixel]`), biases |
| `w2.hex`, `b2.hex` | 8,192 / 64 | Layer 2 |
| `w3.hex`, `b3.hex` | 640 / 10 | Layer 3 |
| `img_0.hex` to `img_9.hex` | 784 each | Ten MNIST test images (as pixel bytes) |
| `l1_expected.hex`, `l2_expected.hex`, `l3_scores.hex` | 128 / 64 / 10 | Golden layer outputs for image 0, used by the testbenches |
| `expected.txt` | 10 | Label and INT8 prediction of each test image |
| `quant_params.txt` | - | Accuracies, per-layer shifts and accumulator scales |

Weights are written as 2-digit two's-complement hex, biases as 8-digit two's-complement hex. The export script reads every file back and checks that sign extension is correct.

## Hardware design

### Modules

| Module | File | Role |
|---|---|---|
| `mac_unit` | `rtl/mac_unit.v` | Multiplies an unsigned 8-bit pixel by a signed 8-bit weight and accumulates into 32 bits |
| `neuron_unit` | `rtl/neuron_unit.v` | Adds bias, applies ReLU, shifts right by `SHIFT` (a parameter) and clamps to 127 |
| `score_unit` | `rtl/score_unit.v` | Output-layer version: bias addition only, raw 32-bit score |
| `layer_engine` | `rtl/layer_engine.v` | Parameterized layer controller (FSM, weight and bias memories, MAC, output unit). One module is reused for all three layers |
| `argmax_unit` | `rtl/argmax_unit.v` | Tracks the largest of the 10 scores and its index |
| `nn_top` | `rtl/nn_top.v` | Chains the three layer engines, holds the image RAM and the two activation RAMs, controls argmax |
| `demo_core` | `rtl/demo_core.v` | Board demo: 4 stored images, switch selection, debounced button, LED outputs |
| `clk_gen` | `rtl/clk_gen.v` | Turns the 125 MHz board clock into 80 MHz with an MMCM |
| `pynq_top` | `rtl/pynq_top.v` | Top level for the PYNQ-Z2 (pins, clock, reset) |

### Layer engine operation

Memories use synchronous reads so that they map to Block RAM. Per neuron the engine runs these states: `RUN` (stream all inputs and weights through the MAC), `DRAIN` (let the last product reach the accumulator), `EMIT` (apply bias, ReLU, shift and clamp, then register the output with a valid pulse), then it moves to the next neuron. After the last neuron it pulses `done`. The weight address is a running counter, so no multiplier is needed for address calculation.

### `nn_top` interface

| Port | Direction | Description |
|---|---|---|
| `clk`, `reset` | in | Clock and synchronous reset |
| `start` | in | Starts an inference (rising edge) |
| `img_we`, `img_waddr[9:0]`, `img_wdata[7:0]` | in | Write port for the 784-pixel image RAM. Writes are ignored while `busy` is high or for addresses of 784 or more |
| `busy` | out | High during an inference |
| `done` | out | High when `predicted_digit` is valid, until the next start |
| `predicted_digit[3:0]` | out | Result, 0 to 9 |

Parameters `SHIFT1` and `SHIFT2` default to 11 and 8 and must match `quant_params.txt` if the model is retrained.

Latency: **109,597 clock cycles** per image, dominated by layer 1 (128 neurons x 784 inputs).

### Board demo logic (`demo_core`)

On a button press the controller copies the selected 784-byte image from a ROM into the accelerator's image RAM, starts the network, waits for it to finish, and drives the outputs. The button is debounced (10 ms), the switches are synchronized, and a press during a run is ignored. A second comparison checks the result against the stored true label of the selected image.

## Verification

All Verilog modules have self-checking testbenches that print `[PASSED]` or `[FAILED]`.

| Testbench | What it checks | Result |
|---|---|---|
| `tb_mac_unit` | Three multiply-accumulate steps (100x2, 50x-3, 200x4) give 850 | Pass |
| `tb_neuron_unit` | 15 cases: ReLU, shifts of 8 and 11, clamp at 127, boundary values, negative bias, raw score unit | Pass |
| `tb_argmax_unit` | Ten scores, expects digit 7 with score 1050 | Pass |
| `tb_layer_engine` | Runs all three layer engines and argmax with real weights and compares every output to the Python golden values (128 + 64 + 10 outputs, plus the argmax result) | Pass |
| `tb_nn_top` | Loads 10 images through the write port, runs the full chain, checks every predicted digit, checks layer 1 and layer 2 contents and the argmax score for image 0, checks that garbage writes during a run are ignored | 10/10 correct |
| `tb_demo_core` | Four stored images through the demo logic, LED values, green/red result logic, button glitch rejection | Pass |

The Python integer model (`int_inference`) reproduces the hardware arithmetic exactly, so a pass in simulation means the RTL matches the quantized model bit for bit.

## FPGA implementation results

### Initial synthesis (Artix-7 `xc7a35tcpg236-1`, `nn_top` only, 100 MHz target)

| Resource | Used | Available |
|---|---|---|
| Slice LUTs | 666 | 20,800 (3.2%) |
| Flip-flops | 357 | 41,600 (0.86%) |
| Block RAM tiles | 36 | 50 (72%) |
| DSP slices | 0 | 90 |
| Latches | 0 | - |

Timing at 100 MHz: setup slack **+0.368 ns**, hold slack **+0.066 ns**, pulse-width slack +3.750 ns, no failing endpoints. The multipliers were built from LUTs (no DSP blocks). The critical path runs from the layer 1 activation RAM through the layer 2 multiplier into its accumulator.

### Final target: PYNQ-Z2 (Zynq-7020 `xc7z020clg400-1`, `pynq_top`)

| Resource | Used | Available |
|---|---|---|
| Slice LUTs | _fill in from your report_ | 53,200 |
| Flip-flops | _fill in from your report_ | 106,400 |
| Block RAM tiles | _fill in from your report_ | 140 |
| DSP slices | _fill in from your report_ | 220 |
| Setup slack (80 MHz) | _fill in from your report_ | - |

The board's 125 MHz clock is converted to 80 MHz by an MMCM. 80 MHz was chosen instead of 100 MHz to leave timing margin, since the critical path had only 0.37 ns of slack at 100 MHz.

## Hardware demo on PYNQ-Z2

The demo stores four MNIST test images inside the FPGA: a 7, a 2, a 0 and a 9. The two slide switches pick one of them, and a button starts the network. The predicted digit is shown in binary on four LEDs, and a colour LED says whether the answer matches the image's true label.

| Control | Function |
|---|---|
| SW1, SW0 | Select the stored image (slot 0 to 3) |
| BTN0 | Run the network on the selected image |
| BTN3 | Reset |
| LD0 to LD3 | Predicted digit in binary (LD3 is the most significant bit) |
| LD4 green | Prediction matches the true label |
| LD4 red | Prediction does not match |
| LD5 blue | Network is running (about 1 ms, too short to see) |

| Switch value `{SW1, SW0}` | Image | Expected LEDs (LD3 LD2 LD1 LD0) |
|---|---|---|
| `00` | 7 | 0 1 1 1 |
| `01` | 2 | 0 0 1 0 |
| `10` | 0 | 0 0 0 0 (green LED on) |
| `11` | 9 | 1 0 0 1 |

On our board, a switch pushed down reads as logic 1 and a switch pushed up reads as logic 0. All four images gave the expected output on the physical board with the green LED lit. Add your photos or video clips under `docs/images/` and reference them here.

### PYNQ-Z2 pin assignments (`constraints/pynq_z2.xdc`)

| Signal | Pin |
|---|---|
| `sysclk` (125 MHz) | H16 |
| `btn[0]` to `btn[3]` | D19, D20, L20, L19 |
| `sw[0]`, `sw[1]` | M20, M19 |
| `led[0]` to `led[3]` | R14, P14, N16, M14 |
| `led4_g`, `led4_r` | G17, N15 |
| `led5_b` | G14 |

## Architecture exploration

To check whether a different network size would help, four architectures were trained on MNIST (3 runs each, same recipe, scikit-learn MLP, 20 epochs, no augmentation) and scored on the 10,000 test images. Precision, recall and F1 are macro-averaged over the 10 digits.

| Hidden layers | Parameters | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | INT8 accuracy (%) |
|---|---|---|---|---|---|---|
| 128, 64 (used in this project) | 109,386 | 97.70 | 97.70 | 97.66 | 97.67 | 97.69 |
| 128, 64, 32 | 111,146 | 97.74 | 97.73 | 97.73 | 97.73 | 97.70 |
| 128, 64, 32, 16 | 111,514 | 97.65 | 97.65 | 97.62 | 97.63 | 97.61 |
| 100, 50 | 84,060 | 97.63 | 97.63 | 97.62 | 97.62 | 97.60 |

Conclusions:

- All four reach about 97.6 to 97.7%. The differences (5 to 10 images out of 10,000) are smaller than the variation between random seeds (0.06 to 0.25 points), so none is clearly better.
- Quantization to INT8 costs at most about 0.04 points in every case.
- The first layer dominates both memory (784 x 128 = 100,352 of about 109,000 parameters) and run time. A 100 → 50 network would cut parameters by about 23% and cycles by about 22% for the same accuracy.
- The final model uses 128 → 64 → 10, which is already verified in simulation and on the board. Deeper networks would need more layer engines in hardware.

These numbers come from a simpler training recipe than the final model (which reaches 98.09%), so they are meant for comparing architectures. The script `software/compare_architectures.py` repeats the comparison with the project's PyTorch recipe.

## Repository structure

```
.
├── README.md
├── software/
│   ├── mnist_fpga_phase1_to_3.py     training, quantization, hex export
│   ├── draw_and_test.py              draw a digit in Colab and test float and INT8 models
│   └── compare_architectures.py      architecture comparison with metrics
├── rtl/
│   ├── mac_unit.v
│   ├── neuron_unit.v
│   ├── score_unit.v
│   ├── argmax_unit.v
│   ├── layer_engine.v
│   ├── nn_top.v
│   ├── demo_core.v
│   ├── clk_gen.v
│   └── pynq_top.v
├── tb/
│   ├── tb_mac_unit.v
│   ├── tb_neuron_unit.v
│   ├── tb_argmax_unit.v
│   ├── tb_layer_engine.v
│   ├── tb_nn_top.v
│   └── tb_demo_core.v
├── constraints/
│   └── pynq_z2.xdc
├── weights/
│   ├── w1.hex  b1.hex  w2.hex  b2.hex  w3.hex  b3.hex
│   ├── img_0.hex ... img_9.hex
│   ├── l1_expected.hex  l2_expected.hex  l3_scores.hex
│   ├── demo_images.hex               the 4 images stored on the board
│   ├── expected.txt
│   └── quant_params.txt
└── docs/
    └── images/                       board photos, waveforms, reports
```

## How to reproduce

### 1. Train, quantize and export (Google Colab)

1. Open a Colab notebook and paste or upload `software/mnist_fpga_phase1_to_3.py`.
2. Run it. It trains the model, prints the float and INT8 accuracy and the two layer shifts, and creates `fpga_export.zip` with all `.hex` files and test vectors.
3. Copy the extracted files into `weights/`. Note the printed shifts (11 and 8 for the reference model) and update `SHIFT1` and `SHIFT2` in `nn_top.v` if they differ.

Optional: run `software/draw_and_test.py` in the same session to draw a digit with the mouse and see the float and INT8 predictions.

### 2. Simulate (Vivado)

1. Create an RTL project and add the files from `rtl/` (design sources) and `tb/` (simulation sources).
2. Add the `.hex` files from `weights/` as simulation sources.
3. Make sure `SHIFT1` is 11 in `tb_layer_engine.v` (matching the model).
4. Set a testbench as the simulation top, run behavioral simulation and type `run all` in the Tcl console. Look for the `[PASSED]` line. Suggested order: `tb_mac_unit`, `tb_neuron_unit`, `tb_argmax_unit`, `tb_layer_engine`, `tb_nn_top`, `tb_demo_core`.

### 3. Synthesize and implement

1. For the board build, select the part `xc7z020clg400-1` and set `pynq_top` as the top module. Add `constraints/pynq_z2.xdc`.
2. **Important:** Vivado synthesis does not find the `.hex` files by their bare file names. Edit the file paths (`W_FILE`, `B_FILE` in `nn_top.v` and `IMG_FILE` in `demo_core.v`) to the full path of your `weights/` folder, using forward slashes (for example `C:/path/to/weights/w1.hex`). Without this, the weights silently become zero and Vivado removes most of the design (0 Block RAM in the utilization report is the warning sign).
3. Run Synthesis, Implementation and Generate Bitstream. Check the utilization and timing reports.

### 4. Program the board

1. Connect the PYNQ-Z2 with the micro-USB cable and switch it on.
2. In Vivado, Open Hardware Manager, Open Target, Auto Connect, Program Device, and choose the generated `pynq_top.bit`. The DONE LED turns on when the FPGA is configured.
3. Set the switches, press BTN0, and read the LEDs.

If nothing responds, press BTN3 to reset and try again. The board's 125 MHz clock comes from the Ethernet chip, and on some setups it only starts when the board has booted from its SD card or an Ethernet cable is plugged in.

## Problems found and fixed

Building this project involved several real bugs and tool issues. They are documented here because they shaped the final design.

| Area | Problem | Fix |
|---|---|---|
| Hex export | Biases were exported as 2-digit int8 but loaded into 32-bit memory, so negative biases became large positive numbers | Biases exported as 8-digit INT32 |
| Quantization | Biases used their own scale instead of the accumulator scale | `bias_q = round(b * S)` with `S = sw * input_scale` |
| Activation scaling | A fixed right shift of 8 saturated almost all layer 1 activations at 127 | Per-layer shifts calibrated from data (11 and 8) |
| Neuron unit | Logical shift on negative values, and layer 3 cannot use an 8-bit clamped output | Arithmetic shift with ReLU first, and a separate raw `score_unit` for layer 3 |
| Layer engine | The image memory was never loaded, the last pixel was dropped by a pipeline-timing error, there was no output-valid signal, and the testbench only checked that `done` rose | Rewritten with a drain state, `out_valid`, external image memory, and golden-value testbenches |
| Top level | Layers 2 and 3 were missing, argmax was never fed, only one neuron was stored | Full three-layer chain with RAMs, argmax reset and start sequencing |
| Vivado synthesis | Hex files not found, so BRAM count was 0 and the design was optimized away | Full file paths for `$readmemh` |
| Vivado project | Project part was an Artix-7 chip while the pin constraints were for the Zynq board | Changed the part to `xc7z020clg400-1` |
| Board I/O | The PYNQ-Z2's USB serial port is wired to the ARM processor, not to the FPGA fabric | Demo uses stored images and switches. UART input to be added with a USB-to-TTL adapter or the ARM side |

## Limitations and future work

- **Live input:** the board demo uses four stored test images. Sending a hand-drawn digit from the PC requires a UART path to the FPGA fabric: either a USB-to-TTL adapter on a PMOD header with a UART receiver in Verilog, or an ARM (PYNQ) based AXI interface. The PC-side preprocessing (crop, scale to 20 x 20, center by center of mass) is already implemented in `draw_and_test.py`.
- **DSP usage:** the multipliers were synthesized in LUTs. Forcing DSP blocks should free LUTs and shorten the critical path.
- **Speed:** layer 1 is processed with a single MAC. Using several MACs in parallel would reduce the 109,597-cycle latency.
- **Model:** a smaller 100 → 50 network, quantization-aware training, or a small convolutional network are possible improvements.
- **Accuracy on hand-drawn digits** is lower than on the MNIST test set and depends on how the digit is drawn and preprocessed.

## Tools and versions

| Tool | Use |
|---|---|
| Python, PyTorch, NumPy, SciPy, scikit-learn, Matplotlib | Training, quantization, preprocessing, metrics |
| Google Colab | Training and export |
| Xilinx Vivado 2020.1 | Simulation, synthesis, implementation, programming |
| Icarus Verilog | Additional simulation cross-checks |
| Verilog (Verilog-2001 with `$clog2`) | RTL |
| PYNQ-Z2 (TUL, Zynq-7020) | Target board |

## References

- Y. LeCun, C. Cortes, C. Burges, "The MNIST database of handwritten digits".
- PyTorch documentation, `torch.nn` and `torchvision.datasets.MNIST`.
- Xilinx / AMD, Vivado Design Suite User Guide: Synthesis, and 7 Series FPGAs Clocking Resources (MMCM).
- TUL, PYNQ-Z2 board reference manual and pin constraints.
