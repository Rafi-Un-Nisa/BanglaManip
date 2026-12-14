# Overfitting & Error Analysis Report (1,293 Expanded Dataset)

## 1. Training vs. Development Loss Overfitting Diagnosis

Fine-tuning `csebuetnlp/banglabert` for 4 epochs (`lr=2e-5`, `weight_decay=0.01`) revealed clear late-epoch memorization after Epoch 2 on both turn-level tasks, confirming why **dev Macro-F1 early checkpointing** (`best_ep=2` for turn tasks, `best_ep=4` for conversation) was essential:

| task | epoch | train_loss | dev_loss | dev_accuracy | dev_macro_f1 | dev_pos_f1 | dev_neg_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| conversation | 1 | 0.6170 | 0.5992 | 0.6745 | 0.6643 | 0.7229 | 0.6057 |
| conversation | 2 | 0.4789 | 0.5425 | 0.7453 | 0.7141 | 0.8085 | 0.6197 |
| conversation | 3 | 0.3517 | 0.6475 | 0.7500 | 0.7204 | 0.8114 | 0.6294 |
| conversation | 4 | 0.2728 | 0.7006 | 0.7453 | 0.7247 | 0.8000 | 0.6493 |
| turn_target | 1 | 0.5650 | 0.5362 | 0.7526 | 0.7287 | 0.6482 | 0.8093 |
| turn_target | 2 | 0.3908 | 0.5738 | 0.7559 | 0.7355 | 0.6622 | 0.8089 |
| turn_target | 3 | 0.2678 | 0.8312 | 0.7445 | 0.7135 | 0.6191 | 0.8078 |
| turn_target | 4 | 0.1663 | 1.0155 | 0.7421 | 0.7081 | 0.6084 | 0.8077 |
| turn_target_context | 1 | 0.6301 | 0.5445 | 0.7591 | 0.7295 | 0.6400 | 0.8190 |
| turn_target_context | 2 | 0.4578 | 0.6824 | 0.7705 | 0.7394 | 0.6493 | 0.8294 |
| turn_target_context | 3 | 0.3571 | 1.0818 | 0.7689 | 0.7160 | 0.5934 | 0.8385 |
| turn_target_context | 4 | 0.2469 | 1.2316 | 0.7689 | 0.7284 | 0.6235 | 0.8332 |

- **Conversation-level:** `train_loss` drops `0.617 -> 0.273`, while `dev_loss` bottoms at Epoch 2 (`0.543`) and rises slightly to `0.701` by Epoch 4 while `dev_macro_f1` edges up to `0.7247` (test `0.7534`).
- **Turn Target-only:** `dev_loss` rises sharply from `0.574` (Epoch 2) to `1.016` (Epoch 4) as `dev_macro_f1` drops from `0.7355` to `0.7081`. Selecting Epoch 2 generalizes cleanly to `0.7642` test Macro-F1.
- **Turn+RetroContext:** `dev_loss` climbs steepest (`0.545 -> 0.682 -> 1.082 -> 1.232`), showing high capacity for memorizing training conversation contexts. Early checkpointing at Epoch 2 retains peak generalization (`dev 0.7394 -> test 0.7467`, zero dev-to-test drop).

---

## 2. Held-Out Test Performance by Unseen Source Domain (`n = 186` Convs, `1,103` Turns)

All three held-out movie domains (`Andhadhun`, `Darlings`, `Haseen Dillruba`) contain **64.3%** manipulative conversations (`35.7%` benign), whereas `news article` (`n = 2`) is `100.0%` manipulative (`accuracy = pos_recall` only on that 2-sample slice). Almost all residual conversation and turn errors occur on the unseen movie domains (`Darlings`, `Haseen Dillruba`, `Andhadhun`), while `crossp`, `facebook post`, and `synthetic` reach `0.85–1.00` Macro-F1.

### Conversation-Level: Frozen BanglaBERT + LR (`0.7788` Test Macro-F1)
| source_type | n | pos_rate | accuracy | macro_f1 | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| crossp | 15 | 26.7% | 1.0000 | 1.0000 | 11 | 0 | 0 | 4 |
| facebook post | 17 | 82.4% | 1.0000 | 1.0000 | 3 | 0 | 0 | 14 |
| movie (Andhadhun) | 14 | 64.3% | 0.7857 | 0.7754 | 4 | 1 | 2 | 7 |
| movie (Darlings) | 56 | 64.3% | 0.7321 | 0.6778 | 9 | 11 | 4 | 32 |
| movie (Haseen Dillruba) | 56 | 64.3% | 0.6964 | 0.6884 | 15 | 5 | 12 | 24 |
| news article | 2 | 100.0% | 1.0000 | 1.0000 | 0 | 0 | 0 | 2 |
| synthetic | 26 | 80.8% | 0.9231 | 0.8523 | 3 | 2 | 0 | 21 |

### Conversation-Level: Fine-Tuned BanglaBERT (`0.7534` Test Macro-F1)
| source_type | n | pos_rate | accuracy | macro_f1 | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| crossp | 15 | 26.7% | 1.0000 | 1.0000 | 11 | 0 | 0 | 4 |
| facebook post | 17 | 82.4% | 1.0000 | 1.0000 | 3 | 0 | 0 | 14 |
| movie (Andhadhun) | 14 | 64.3% | 0.7857 | 0.7846 | 5 | 0 | 3 | 6 |
| movie (Darlings) | 56 | 64.3% | 0.6429 | 0.5906 | 8 | 12 | 8 | 28 |
| movie (Haseen Dillruba) | 56 | 64.3% | 0.6786 | 0.6680 | 14 | 6 | 12 | 24 |
| news article | 2 | 100.0% | 1.0000 | 1.0000 | 0 | 0 | 0 | 2 |
| synthetic | 26 | 80.8% | 0.9615 | 0.9328 | 4 | 1 | 0 | 21 |

### Turn Target-only: Fine-Tuned BanglaBERT (`0.7642` Test Macro-F1)
| source_type | n | pos_rate | accuracy | macro_f1 | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| crossp | 101 | 10.9% | 0.9406 | 0.8581 | 86 | 4 | 2 | 9 |
| facebook post | 130 | 36.2% | 0.9154 | 0.9039 | 82 | 1 | 10 | 37 |
| movie (Andhadhun) | 85 | 32.9% | 0.6471 | 0.6006 | 42 | 15 | 15 | 13 |
| movie (Darlings) | 304 | 35.9% | 0.6711 | 0.6611 | 128 | 67 | 33 | 76 |
| movie (Haseen Dillruba) | 300 | 36.0% | 0.7233 | 0.7170 | 131 | 61 | 22 | 86 |
| news article | 17 | 47.1% | 1.0000 | 1.0000 | 9 | 0 | 0 | 8 |
| synthetic | 166 | 30.7% | 0.9458 | 0.9360 | 111 | 4 | 5 | 46 |

### Turn+RetroContext: Fine-Tuned BanglaBERT (`0.7467` Test Macro-F1)
| source_type | n | pos_rate | accuracy | macro_f1 | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| crossp | 101 | 10.9% | 0.9802 | 0.9445 | 90 | 0 | 2 | 9 |
| facebook post | 130 | 36.2% | 0.9077 | 0.8945 | 82 | 1 | 11 | 36 |
| movie (Andhadhun) | 85 | 32.9% | 0.6353 | 0.5751 | 43 | 14 | 17 | 11 |
| movie (Darlings) | 304 | 35.9% | 0.6579 | 0.6296 | 142 | 53 | 51 | 58 |
| movie (Haseen Dillruba) | 300 | 36.0% | 0.7333 | 0.7095 | 153 | 39 | 41 | 67 |
| news article | 17 | 47.1% | 1.0000 | 1.0000 | 9 | 0 | 0 | 8 |
| synthetic | 166 | 30.7% | 0.9157 | 0.8987 | 110 | 5 | 9 | 42 |

---

## 3. Stage-1 Conversation Gate Trade-Off (`Turn+RetroContext` vs. `Turn E2E Gated`)

| task | model | macro_f1 | pos_precision | pos_recall | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| turn_target_context | tfidf_logreg | 0.6939 | 0.6164 | 0.5414 | 122 | 166 | 196 |
| turn_target_context | frozen_banglabert_logreg | 0.7319 | 0.5866 | 0.7762 | 198 | 81 | 281 |
| turn_target_context | frozen_banglabert_linearsvc | 0.7206 | 0.5675 | 0.7901 | 218 | 76 | 286 |
| turn_target_context | finetuned_banglabert | 0.7467 | 0.6735 | 0.6381 | 112 | 131 | 231 |
| turn_e2e | tfidf_logreg | 0.6924 | 0.6464 | 0.5000 | 99 | 181 | 181 |
| turn_e2e | frozen_banglabert_logreg | 0.7542 | 0.6505 | 0.7044 | 137 | 107 | 255 |
| turn_e2e | frozen_banglabert_linearsvc | 0.7436 | 0.6354 | 0.6934 | 144 | 111 | 251 |
| turn_e2e | finetuned_banglabert | 0.7435 | 0.7158 | 0.5773 | 83 | 153 | 209 |
| turn_e2e | hybrid_e2e_frozen_lr_plus_ft_ctx | 0.7427 | 0.7133 | 0.5773 | 84 | 153 | 209 |

- **Precision gain vs. FN propagation:** Applying Stage-1 gating consistently cuts turn false positives (`Frozen+LR`: `198 -> 137`; `Fine-Tuned`: `112 -> 83`), raising positive precision. However, whenever Stage 1 misses a manipulative conversation (`fn=18` for Frozen+LR vs. `fn=23` for Fine-Tuned), every manipulative turn inside it is forced to `0` (`Frozen+LR fn`: `81 -> 107`; `Fine-Tuned fn`: `131 -> 153`).
- **Hybrid E2E vs. Single-Family E2E (`0.7427` vs. `0.7542` Frozen+LR and `0.7435` Fine-Tuned):** Swapping Stage 1 to `Frozen+LR` (`18` conv FNs) while keeping Stage 2 as `Fine-Tuned Turn+RetroContext` changes test Macro-F1 by `-0.0009` relative to `Fine-Tuned E2E` (`0.7435 -> 0.7427`).

---

## 4. High-Confidence Error Inspection (Held-Out Test)

### Top Fine-Tuned Conversation False Positives (Benign labeled `0`, predicted `1`)
| conversation_id | source_type | n_turns | ft_prob | lr_pred |
| --- | --- | --- | --- | --- |
| conv_485 | movie (Darlings) | 6 | 0.9696 | 1 |
| conv_495 | movie (Darlings) | 6 | 0.9682 | 1 |
| conv_684 | movie (Haseen Dillruba) | 6 | 0.9655 | 1 |
| conv_483 | movie (Darlings) | 6 | 0.9643 | 1 |
| conv_481 | movie (Darlings) | 6 | 0.9641 | 1 |

### Top Fine-Tuned Conversation False Negatives (Manipulative labeled `1`, predicted `0`)
| conversation_id | source_type | n_turns | ft_prob | lr_pred |
| --- | --- | --- | --- | --- |
| conv_678 | movie (Haseen Dillruba) | 6 | 0.0346 | 0 |
| conv_645 | movie (Haseen Dillruba) | 6 | 0.0357 | 0 |
| conv_521 | movie (Darlings) | 6 | 0.0361 | 0 |
| conv_491 | movie (Darlings) | 6 | 0.0374 | 0 |
| conv_500 | movie (Darlings) | 6 | 0.0390 | 0 |

### Top Fine-Tuned `Turn+RetroContext` False Positives
| conversation_id | turn_id | source_type | n_turns | tc_prob |
| --- | --- | --- | --- | --- |
| conv_682 | T05 | movie (Haseen Dillruba) | 6 | 0.9772 |
| conv_366 | T06 | synthetic | 6 | 0.9771 |
| conv_511 | T03 | movie (Darlings) | 6 | 0.9761 |
| conv_495 | T05 | movie (Darlings) | 6 | 0.9760 |
| conv_485 | T04 | movie (Darlings) | 6 | 0.9759 |

### Top Fine-Tuned `Turn+RetroContext` False Negatives
| conversation_id | turn_id | source_type | n_turns | tc_prob |
| --- | --- | --- | --- | --- |
| conv_474 | T05 | movie (Darlings) | 6 | 0.0275 |
| conv_674 | T02 | movie (Haseen Dillruba) | 6 | 0.0277 |
| conv_521 | T06 | movie (Darlings) | 6 | 0.0283 |
| conv_501 | T05 | movie (Darlings) | 6 | 0.0290 |
| conv_645 | T02 | movie (Haseen Dillruba) | 6 | 0.0291 |
