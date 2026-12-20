# Native 4-Bit QLoRA vs. Prompting and Translation for Roman Urdu Toxicity Detection

**Authors:** Haseeb Ashfaq Janjua, Syeda Hania Farhan Hashmi, Abeeha Aamir, and Abeera Ajmal  
**Course:** CS 5316 – NLP Theory and Applications | Department of Computer Science, SBASSE, LUMS

## Overview
This repository contains the complete experimental pipeline, statistical testing suite, post-hoc calibration code, error taxonomies, and publication figure generators for our study on **Roman Urdu toxicity detection** using the parallel **PURUTT** corpus (72,771 comments; 18.0% toxic).

Operating strictly within a **single free 16 GB NVIDIA Tesla T4 GPU**, we evaluate **native 4-bit NormalFloat QLoRA** adaptation of `Qwen/Qwen2.5-7B-Instruct` (10.09M / 0.1323% trainable parameters) with prompt loss masking, single-pass next-token logit scoring (`logits_to_keep=1`), zero-leakage Bayes prior shifting + validation temperature scaling, and low-$N$ active sampling against:
- Classical lexical baselines (`TF-IDF + LinearSVC`)
- Fine-tuned transformer encoders (`xlm-roberta-base`, `roberta-base`)
- 4-bit in-context prompting (0-shot, 3-seed 4-shot, 8-shot)
- Offline translate-then-classify pipelines (`QwenMT-EN`, following HTTP 429 rate-limiting on unauthenticated `GoogleTranslator` scraping)

---

## Key Results

### Main Holdout Benchmark (`Balanced_3k`: 50%/50% | `Imbalanced_3k`: 18%/82%)
| Model / Paradigm | Script ($N$, Prior) | Bal-3k MF1 | Imb-3k Raw TF1 | Imb-3k Adj TF1 | Imb-3k T+B TF1 | Imb-3k PR-AUC | Cal. ECE | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B 0-Shot | RU (0) | 0.8086 | 0.5820 | 0.6069 | 0.6805 | 0.7489 | 0.053 | 95.6 |
| Qwen2.5-7B 4-Shot (mean, 3 seeds) | RU (4) | 0.8033 | 0.5841 | 0.6053 | — | 0.6886 | — | 267.7 |
| Qwen2.5-7B 8-Shot (seed 42) | RU (8, 50/50) | 0.8380 | 0.6597 | 0.6751 | — | 0.7417 | — | 446.6 |
| TF-IDF + LinearSVC | RU (10k, 50/50) | 0.8703 | 0.7045 | — | — | 0.8184 | — | 0.02 |
| XLM-R (`xlm-roberta-base`) | RU (10k, 50/50) | 0.8890 | 0.7343 | 0.7533 | 0.7629 | 0.8601 | 0.022 | 1.53 |
| XLM-R (`xlm-roberta-base`) | Urdu (10k, 50/50) | 0.9250 | 0.8123 | 0.8385 | 0.8423 | 0.9231 | 0.018 | 1.52 |
| **QLoRA Qwen2.5-7B** | RU (500, 50/50) | 0.8540 | 0.6945 | 0.7111 | 0.6822 | 0.7920 | 0.032 | 121.1 |
| **QLoRA Qwen2.5-7B** | RU (1k, Diversity) | 0.8733 | 0.7327 | 0.7529 | 0.7422 | 0.8313 | **0.011** | 131.7 |
| **QLoRA Qwen2.5-7B** | RU (5k, 50/50) | 0.9203 | 0.7920 | 0.8169 | 0.8212 | 0.9062 | 0.020 | 121.3 |
| **QLoRA Qwen2.5-7B** | RU (10k, 50/50) | **0.9230** | 0.8206 | **0.8413** | **0.8462** | **0.9298** | 0.016 | 112.7 |
| **QLoRA Qwen2.5-7B** | RU (10k, 18/82) | 0.9036 | **0.8389** | 0.8389 | 0.8389 | 0.9278 | 0.019 | 117.0 |
| **QLoRA Qwen2.5-7B** | Urdu (10k, 50/50) | **0.9300** | 0.8319 | **0.8667** | **0.8736** | **0.9425** | 0.021 | 137.9 |

### Phase 5 Controlled Translation Benchmark ($N=1{,}000$, `test_imb_1000`)
- **Native QLoRA-1k** vs. **QwenMT-EN QLoRA-1k:** `0.7626` vs. `0.6209` Adj Toxic-F1 (**+14.17 pp**), `0.8608` vs. `0.6775` PR-AUC (**+18.33 pp**), at **104.0 vs. 560.7 ms/row** (**5.4× faster**).

---

## Repository Structure & Notebook Run Order

All experiments use fixed seed `42` and lock `CUDA_VISIBLE_DEVICES=0` for single-T4 VRAM/latency parity.

| Step | Notebook | Description | Compute | Key Output Archive |
|---:|---|---|---|---|
| 1 | `notebooks/01_phase1_splits_sampling_tfidf.ipynb` | Leak-free Balanced (50/50) & Imbalanced (18/82) splits from `PURUTT.xlsx`; MiniLM-L12-v2 K-Means Diversity, 5-fold OOF LinearSVC Uncertainty, and Hybrid subsets; TF-IDF + LinearSVC baselines | Kaggle CPU/GPU (~2 min) | `purutt_project_splits.zip` |
| 2 | `notebooks/02_phase2_imbalanced_splits_xlmr.ipynb` | Text-deduplicated `train_10k_imb` & `val_2k_imb` splits; imbalanced TF-IDF; 14 `xlm-roberta-base` fine-tuning runs | 1× T4 GPU (~31 min) | `phase2_outputs.zip` |
| 3 | `notebooks/03_phase3a_qwen_prompting.ipynb` | 4-bit `Qwen2.5-7B-Instruct` 0-shot (RU/Urdu), 4-shot (seeds 42/1/2), and 8-shot prompting with single-pass logit scoring & greedy-agreement sanity checks | 1× T4 GPU (~154 min) | `phase3a_outputs.zip` |
| 4 | `notebooks/04_phase3b_qlora_scaling_500_to_5k.ipynb` | Native Roman Urdu 4-bit NF4 QLoRA scaling at $N \in \{500, 1000, 5000\}$ (prompt loss masking, `group_by_length`, epoch-end `val_bal` selection) | 1× T4 GPU (~175 min) | `phase3b_preds_and_results.zip` |
| 5 | `notebooks/05_phase3c_qlora_10k_script_imbalanced.ipynb` | 10k 4-bit QLoRA: Roman Urdu Balanced (`QLoRA_RU_10000`), Perso-Arabic Urdu control (`QLoRA_Urdu_10000`), and Roman Urdu Natural Imbalanced (`QLoRA_RU_10000_Imbalanced`) | 1× T4 GPU (~528 min) | `phase3c_preds_and_results.zip` |
| 6 | `notebooks/06_phase4_qlora_low_n_sampling.ipynb` | Low-$N$ QLoRA sampling ablation (Diversity, Uncertainty, Hybrid at $N \in \{500, 1000\}$) | 1× T4 GPU (~212 min) | `phase4_preds_and_results.zip` |
| 7 | `notebooks/07_phase5_translation_benchmark.ipynb` | Controlled $N=1{,}000$ Native vs. Translate-then-Classify benchmark: `GoogleTranslator` HTTP 429 test, offline 4-bit `QwenMT-EN` translation (3,510 rows, 0% refusals), and 5 classifiers (`Qwen 0-Shot`, `TF-IDF`, `XLM-R`, `RoBERTa`, `QLoRA`) | 1× T4 GPU (~73 min) | `phase5_preds_trans_and_results.zip` |
| 8 | `notebooks/08_phase6_stats_calibration_errors_figures.ipynb` | Cross-split leakage & duplicate audit, TF-IDF full refit, 36 Holm–Bonferroni exact McNemar + paired bootstrap tests, zero-leakage $T{+}\text{Bayes}$ calibration, slice robustness, deduplicated-holdout sensitivity, 120-row manual error taxonomies, and publication figures (`fig1`–`fig10`) | Local CPU (~2 min) | `phase6_outputs.zip` |

Additional directories:
- `results/` — Aggregated benchmark tables, statistical test results, calibration parameters, confusion matrices, slice metrics, and annotated error-analysis CSVs.
- `figures/` — Final high-resolution `.png` and `.pdf` figures used in the IEEE report and presentation slides.

---

## Setup & Reproduction

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
