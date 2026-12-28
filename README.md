# TinyAI-EIS: Hardware- and Noise-Aware Minimal-Frequency EIS Co-Design for Embedded Battery SOH Estimation

![Graphical Abstract](assets/graphical_abstract.png)

Core algorithmic modules, hardware noise models, protocol configurations, Micro-KK STM32 C header, and headline benchmark summaries for **TinyAI**.

## Highlights

- **Multi-Format EIS Physics Audit:** 401 cells across 10 public EIS datasets spanning coin, 18650/21700 cylindrical, EV prismatic, and 628 Ah grid-storage formats (**213×** per-percent SOH aging-signal drop from coin to EV prismatic cells).
- **HNMFS Minimal-Frequency Selection:** Cuts sequential TI BQ79826Z-Q1 BMS sweep duration by **99.5%** and acquisition energy by **99.0%** at $K=4$ tones (`0.48–0.55 mWh/day` for a 100S pack).
- **Micro-KK Physical Consistency Gate:** Train-calibrated sparse Voigt projection (`80` MACCs, `352 B` FP32 RAM) screening severe $1/f$ drift and $>500$ Hz inverter PWM ripple (ROC-AUC `0.9999`).
- **Single-Input INT8 PG-SpecNet:** Achieves **3.51%** (full-spectrum; `3.45%` Mini) and **4.17%** ($K=4$ noisy BMS) 9-dataset $\times$ 5-seed cell-disjoint RMSE, leading all embedded MCU baselines and 4/4 commercial AFE transfer profiles (**3.73%** mean).
- **3-Board STM32 Silicon Verification:** Bare-metal INT8 execution verified on NUCLEO-L4R5ZI (Cortex-M4F), NUCLEO-H7S3L8 (Cortex-M7, **63.25 kB** `<64 kB` boot Flash), and NUCLEO-N657X0-Q (Cortex-M55 + Neural-ART NPU, **0.395 ms**) with **−0.0031 pp** INT8 quantization drift.

## Included Files

```text
TinyAI-EIS/
├── assets/
│   └── graphical_abstract.png         # Graphical Abstract
├── configs/
│   ├── protocol.yaml                  # Frozen curation, CV, and fairness protocol
│   └── hardware_profiles.yaml         # Commercial BMS AFE & STM32 MCU specs
├── src/tinyai/
│   ├── chip_noise.py                  # Datasheet-grounded BMS AFE noise & energy models
│   ├── freq_select.py                 # HNMFS minimal-frequency selector
│   ├── micro_kk.py                    # Train-calibrated sparse Voigt Micro-KK LTI gate
│   └── codesign_models.py             # Causal physics tensors & single-input INT8 PG-SpecNet
├── firmware/
│   ├── README.md                      # STM32 bare-metal verification notes
│   └── micro_kk_gate.h                # On-chip Micro-KK C implementation (80 MACCs)
└── results/
    ├── unified_ab_summary.csv         # 9-dataset x 5-seed Protocol A & B RMSE summary
    └── protocolE_stm32_silicon_summary.json  # 3-board STM32 silicon latency & memory summary
```

## Raw Datasets

All 10 raw EIS datasets are publicly available from their original repositories (Cambridge, KIT-228, LiBforSecUse, Stanford-24, NREL/Denso, Florence-2026, Warwick M50, TNO CALB58, Leonardi-2026, and Tsinghua 628 Ah LFP) as cited in the manuscript.
