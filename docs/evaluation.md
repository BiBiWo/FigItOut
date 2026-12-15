# FigItOut · V6 evaluation

[English overview](../README.md) · [中文首页](../README_CN.md)

The V6 research pipeline processed **14 papers from one research area, 163 pages and 728 text chunks**. Its 200 tasks contained 240 user turns. A multi-turn dialogue counts as one task. This historical run used the EvidenceDesk command, which FigItOut retains. The [EMCAD reading guide](../examples/emcad-synapse.pdf) illustrates how to check [Table 2 of the paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Rahman_EMCAD_Efficient_Multi-scale_Convolutional_Attention_Decoding_for_Medical_Image_Segmentation_CVPR_2024_paper.pdf#page=6). Its Dice scores measure segmentation quality. The task scores below measure how well FigItOut answered questions.

## End-to-end results

| Task | Passed | Rate |
| --- | ---: | ---: |
| Single-paper text | 56 / 70 | 80.0% |
| Cross-paper text | 10 / 30 | 33.3% |
| Multi-turn text | 12 / 20 | 60.0% |
| Insufficient evidence | 15 / 20 | 75.0% |
| Tables | 25 / 30 | 83.3% |
| Architecture diagrams | 12 / 15 | 80.0% |
| Curves and bar charts | 4 / 10 | 40.0% |
| Qualitative segmentation figures | 3 / 5 | 60.0% |
| **Total** | **137 / 200** | **68.5%** |

All 200 tasks produced a nonempty response. Required points were fully covered in 166 tasks. The stricter score also checks task constraints, factual support, final status and citation rules. Median task time was 70.58 seconds and the 95th percentile was 162.50 seconds, including all dialogue turns.

An assistant checked each answer against the passages and images actually read. This was not an independent human blind review. A task-level check cannot establish the proportion of unsupported individual claims. One chart had an ambiguous first point in the reference, and the original score was retained.

## Retrieval and source coverage

| Metric | Result | Population |
| --- | ---: | --- |
| Initial text Hit@5 | 72.50% | 120 tasks with reference text evidence |
| Initial text Recall@5 | 55.85% | Same 120 tasks |
| Cumulative text evidence recall | 81.38% | Same tasks after follow-up searches |
| Visual Hit@5 | 98.33% | 60 figure and table tasks |
| Visual source read coverage | 100% | Same 60 tasks |
| Visual source citation coverage | 95% | Same 60 tasks |

A full-page match counts as a visual hit if it contains the target. Finding a page does not imply reading the right axis, value or label. In particular, four of ten curve and bar-chart answers met the strict rubric.

## Earlier retrieval experiment

A separate development set used five papers and 29 text queries with positive evidence. Only the last question in a dialogue was used here.

| Representation and ranker | Hit@5 | Recall@5 |
| --- | ---: | ---: |
| BM25 on original passages | 44.83% | 39.08% |
| Hybrid on original passages | 34.48% | 27.59% |
| Hybrid with title and location | 62.07% | 56.32% |
| Hybrid with contextual descriptions | 55.17% | 51.72% |
| Hybrid with contextual descriptions and reranking | **72.41%** | **66.67%** |

The combined configuration ranked highest in this small comparison. Adding a reranker to the original hybrid passages alone lowered Hit@5 to 20.69%. The interaction between passage representation and ranking matters here.

## Run conditions and limits

- The V6 run used the service aliases `qwen` for generation and `qwen3.8-27b` for vision, local BGE-small-en-v1.5 embeddings, contextual hybrid retrieval and a MiniLM cross-encoder to rerank 20 candidates down to five.
- The optional answer review was enabled. It applied to 220 of 240 turns and kept the draft on 20 failed review attempts. Cross-task memory was off. The web app defaults to review off. The quick start uses a simpler index.
- The 40 additional boundary cases were outside this run. Experiments with multiple agents have not established a quality gain.
- Private PDFs, evaluation answers, per-task decisions and model responses are excluded. The public repository provides [evaluation code](../examples/research/), [metric definitions](../corecoder/rag/evaluation.py) and this aggregate report. Reproducing the exact scores requires the original data, model service and configuration. Some research scripts target the original SJTU service and are separate from the general-purpose CLI.
