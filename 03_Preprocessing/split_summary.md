# Cleaned Expanded Dataset & Source-Aware Split Summary (`1,293` Conversations)

## 1. Conversation-Level Splits (`70/15/15` Target, Zero Specific-Title Overlap)
| Split | Conversations | % of Total | YES (`1`) | NO (`0`) | YES Rate | Specific Show/Movie Groups Assigned |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `train` | 895 | 69.2% | 533 | 362 | 59.6% | dar-e-nijaat (11), judwaa (542), movie (Aitraaz) (3), movie (Badla) (59) |
| `dev` | 212 | 16.4% | 140 | 72 | 66.0% | movie (Dangal) (44), movie (Drishyam) (54), movie (Gone Girl) (54) |
| `test` | 186 | 14.4% | 122 | 64 | 65.6% | movie (Andhadhun) (14), movie (Darlings) (56), movie (Haseen Dillruba) (56) |

## 2. Turn-Level Splits (Uncertain Turns Excluded From Supervised Labels, Preserved in Context)
- **Total parsed turns:** `8376` across `1,293` conversations
- **Excluded uncertain turns (`is_uncertain=True`):** `466`
- **Clean labeled turns (`is_uncertain=False`):** `7910` (`2162` manipulative, `5748` non-manipulative)

| Split | All Parsed Turns | Uncertain Excluded | Labeled Turns | Manipulative (`1`) | Non-Manipulative (`0`) | Manip. Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 5805 | 231 | 5574 | 1389 | 4185 | 24.9% |
| `dev` | 1361 | 128 | 1233 | 411 | 822 | 33.3% |
| `test` | 1210 | 107 | 1103 | 362 | 741 | 32.8% |

## 3. Broad-Source Stratification Across Splits
| Broad `source_type` | `train` | `dev` | `test` | Total |
| --- | ---: | ---: | ---: | ---: |
| `crossp` | 94 | 16 | 15 | 125 |
| `facebook post` | 51 | 13 | 17 | 81 |
| `news article` | 4 | 0 | 2 | 6 |
| `synthetic` | 124 | 30 | 26 | 180 |
| `youtube comment` | 7 | 1 | 0 | 8 |

## 4. Applied Cleaning Summary (`cleaning_log.csv`)
- `fix_n_speakers_to_parsed`: `94` logged changes
- `fix_n_turns_to_parsed`: `11` logged changes
- `overlap_resolved_to_uncertain`: `9` logged changes
- `drop_invalid_manip_turn_id`: `3` logged changes
