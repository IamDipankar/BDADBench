# BDADBench: Performance Evaluation of Multimodal Large Language Models for Autonomous Driving in Non-Lane-Based Mixed Traffic Under Adverse Roadway Conditions

[![Paper](https://img.shields.io/badge/Paper-ResearchGate-00CCBB?logo=researchgate&logoColor=white)](https://www.researchgate.net/publication/418772749_PERFORMANCE_EVALUATION_OF_MULTIMODAL_LARGE_LANGUAGE_MODELS_FOR_AUTONOMOUS_DRIVING_IN_NON-LANE-BASED_MIXED_TRAFFIC_UNDER_ADVERSE_ROADWAY_CONDITIONS)
[![Dataset](https://img.shields.io/badge/Dataset-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/dipankarmitra01/BDADBench/tree/main)

**BDADBench** is the first Visual Question Answering (VQA) benchmark for evaluating Multimodal Large Language Models (MLLMs) on autonomous driving tasks in Bangladeshi road conditions — characterized by non-lane-based, mixed-traffic environments and adverse roadway challenges.

This benchmark extends and adapts [VLADBench](https://github.com/vlad-bench/vlad-bench) for the unique driving context of Bangladesh.

---

## Resources

- **Conference Paper:** [Read on ResearchGate](https://www.researchgate.net/publication/418772749_PERFORMANCE_EVALUATION_OF_MULTIMODAL_LARGE_LANGUAGE_MODELS_FOR_AUTONOMOUS_DRIVING_IN_NON-LANE-BASED_MIXED_TRAFFIC_UNDER_ADVERSE_ROADWAY_CONDITIONS)
- **Benchmark Dataset:** [Explore on Hugging Face (`dipankarmitra01/BDADBench`)](https://huggingface.co/datasets/dipankarmitra01/BDADBench/tree/main)

---

## Overview

Standard autonomous driving benchmarks assume structured, lane-disciplined traffic. Bangladeshi roads present a fundamentally different challenge: informal lane usage, dense mixed traffic (rickshaws, CNGs, buses, pedestrians), Bengali-script signage, and highly unpredictable road conditions. BDADBench evaluates how well open-weight MLLMs handle this domain under **zero-shot** conditions.

---

## Benchmark Details

| Property | Value |
|---|---|
| Total VQA pairs | 163 |
| Sub-tasks | 17 |
| Task categories | 6 |
| Evaluation setting | Zero-shot |
| Evaluation hardware | NVIDIA RTX 5060 Ti |

### Task Categories

1. Traffic scene understanding
2. Object detection and recognition
3. Traffic sign recognition (including Bengali-script signs)
4. Hazard and risk assessment
5. Driver decision-making
6. Adverse condition perception

---

## Models Evaluated

| Model | Overall Accuracy |
|---|---|
| Qwen2.5-VL-0.8B | ~54% |
| Qwen2.5-VL-2B | ~65% |
| Qwen2.5-VL-4B | ~65% |
| Qwen2.5-VL-2B-Instruct | — |
| Qwen2.5-VL-4B-Instruct | — |

> Exact figures are reported in the [conference paper](https://www.researchgate.net/publication/418772749_PERFORMANCE_EVALUATION_OF_MULTIMODAL_LARGE_LANGUAGE_MODELS_FOR_AUTONOMOUS_DRIVING_IN_NON-LANE-BASED_MIXED_TRAFFIC_UNDER_ADVERSE_ROADWAY_CONDITIONS) and `all_results_metric.xlsx`.

### Key Findings

- **+10.7 pp** accuracy gain scaling from 0.8B → 2B parameters
- Negligible improvement beyond 2B under zero-shot conditions
- **Critical failure** on Bengali-script traffic sign recognition (best: 28.57%)
- All models struggle with unstructured mixed-traffic scene reasoning

---

## Acknowledgements

Built upon [VLADBench](https://github.com/vlad-bench/vlad-bench). Dataset extension approved for academic use by the original authors (Yue Li, USTC).

Funded in part by the BUET Innovation Hub (backed by World Bank and Bangladesh Hi-Tech Park Authority).
