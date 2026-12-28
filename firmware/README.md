# TinyAI_v2 Bare-Metal STM32 Firmware & On-Silicon Verification Suite

Contains the clean, reproducible bare-metal ARM Cortex-M4F / Cortex-M7 C firmware sources flashed onto physical STMicroelectronics Nucleo boards during Protocol E verification:

- `stm32_common/micro_kk_gate.h`: Exact FP32 `sqrtf`-verified sparse Voigt-projection Kramers–Kronig fault screener (`tinyai_micro_kk_score_k4`, 80 MACCs + 2 `sqrtf`).
- `stm32_common/startup_cortex_m.c`: Minimal bare-metal vector table, `.data`/`.bss` initializer, and FPU (`CP10`/`CP11`) enabler.
- `stm32l4r5_bench/`: Linker script (`STM32L4R5ZI`, 2048 kB Flash, 640 kB SRAM, Cortex-M4F) and multi-sample unseen KIT-228 test-set on-silicon evaluator + `DWT->CYCCNT` cycle timer.
- `stm32h7s3_bench/`: Linker script (`STM32H7S3L8`, 64 kB internal boot Flash, AXI SRAM `0x24000000`, Cortex-M7) and multi-sample unseen KIT-228 test-set on-silicon evaluator + `DWT->CYCCNT` cycle timer.

Driven reproducibly via `python scripts/run_stm32_silicon_verify.py`, which invokes ST Edge AI Core 4.0.1 (`stedgeai generate`), compiles with `arm-none-eabi-gcc -O3`, flashes physical boards via `STM32_Programmer_CLI`, and reads back exact per-sample INT8 predictions and `DWT->CYCCNT` cycle counts over SWD.
