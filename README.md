<div align="center">

<img src="assets/figitout.svg" alt="FigItOut — Read the paper. Follow the evidence." width="100%">

**[中文](README_CN.md) · [Quick start](#quick-start) · [Web app](#web-app) · [How it works](#how-it-works) · [Evaluation](#evaluation)**

</div>

# FigItOut · 抠图者

**Read image segmentation papers with the evidence in view.** FigItOut searches PDFs, reads tables and figures, and links answers to the pages it inspected. It was evaluated on 14 segmentation papers.

> On Synapse, PVT-EMCAD-B2 has a higher mean Dice score than B0. Does it also segment the spleen better?

**No.** Mean Dice rose from 81.97% to 83.63%, but spleen Dice fell from 92.66% to 92.17%. The average hides a **0.49 percentage point drop** for the spleen. Check the **SP** column of [EMCAD, CVPR 2024, Table 2 (PDF p. 6)](https://openaccess.thecvf.com/content/CVPR2024/papers/Rahman_EMCAD_Efficient_Multi-scale_Convolutional_Attention_Decoding_for_Medical_Image_Segmentation_CVPR_2024_paper.pdf#page=6).

[![FigItOut showing the cited comparison of mean and spleen Dice on Synapse](assets/workspace.png)](examples/emcad-synapse.pdf)

<sub>Web app with a scripted reply. Open the [two-page reading guide](examples/emcad-synapse.pdf) to check the scores on page 2. It summarizes published results and adds the differences between models.</sub>

## Quick start

Try a page lookup without a model key. Use Python 3.11 in a fresh environment. The first run may download tokenizer data.

```bash
git clone https://github.com/BiBiWo/FigItOut.git
cd FigItOut
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[rag]"
figitout ingest examples/emcad-synapse.pdf --backend offline --index .evidencedesk/emcad-demo
figitout search "spleen Dice" --mode bm25 --top-k 1 --backend offline --index .evidencedesk/emcad-demo
```

Look for `"page": 2` and `Spleen Dice fell by 0.49 points`. Try `"encoder variants"` to find the two backbones on page 1. The demo uses BM25 with a lightweight hash index.

## Web app

Install the local embedding, PDF and web dependencies in the same environment. Copy the template once if you don't already have a `.env` file.

```bash
python -m pip install -e ".[rag,local,pdf,web]"
cp -n .env.example .env
```

Set `EVIDENCEDESK_API_KEY`, `EVIDENCEDESK_BASE_URL` and `EVIDENCEDESK_MODEL` for an OpenAI-compatible model with tool calling. Set `EVIDENCEDESK_VISION_MODEL` to a model that accepts images to read figures. Use the default model selection in the [Chinese web interface](README_CN.md).

```bash
figitout ingest examples/emcad-synapse.pdf --structure-only --index .evidencedesk/papers
figitout figures --corpus examples/emcad-synapse.pdf --index .evidencedesk/papers
figitout serve --no-dispatch --index .evidencedesk/papers
```

Open **[localhost:8765](http://127.0.0.1:8765)**. The first ingest downloads BGE for CPU inference. Replace the PDF path in both commands with a directory of text-based PDFs to use your own library. Keep the originals in place. Each ingest replaces the active snapshot for that index.

> [!IMPORTANT]
> Search and indexing run locally with the settings above. Asking a question can send text and page images to your model provider and incur charges. Use papers you can share with that provider. Keep the app on localhost.

## How it works

<picture>
  <source media="(max-width: 640px)" srcset="assets/architecture-mobile.svg">
  <img width="100%" src="assets/architecture.svg" alt="The agent answers the spleen Dice question by reading passages or figures and checking evidence IDs, paper scope and source versions.">
</picture>

For the [EMCAD Table 2](https://openaccess.thecvf.com/content/CVPR2024/papers/Rahman_EMCAD_Efficient_Multi-scale_Convolutional_Attention_Decoding_for_Medical_Image_Segmentation_CVPR_2024_paper.pdf#page=6) question, the agent can read text, inspect the figure, or use both. Only sources it actually reads enter the evidence ledger for citation checks.

| What you can check | Where to look |
| --- | --- |
| How a passage ranked | [Retrieval](corecoder/rag/index.py) fuses keyword and vector rankings. Optional [reranking](corecoder/rag/reranking.py) scores the shortlist. |
| Whether the agent read the source | [Research runner](corecoder/rag/research.py) checks citation IDs against material read within the selected scope. |
| What the figure actually shows | [Visual tools](corecoder/rag/visual.py) keep the original page or crop alongside the model's interpretation. |
| What carries over to a new session | [SQLite memory](corecoder/rag/memory.py) stores explicit preferences and notes separately from paper evidence. |

## Evaluation

**137 of 200 tasks passed all checks (68.5%)** in the V6 evaluation across 14 segmentation papers, 163 pages and 240 user turns. A pass required coverage of the requested points, supported claims, valid citations and compliance with task constraints.

| Task | Passed | Rate |
| --- | ---: | ---: |
| Tables | 25 / 30 | 83.3% |
| Single-paper text | 56 / 70 | 80.0% |
| Architecture diagrams | 12 / 15 | 80.0% |
| Multi-turn questions | 12 / 20 | 60.0% |
| Cross-paper comparisons | 10 / 30 | 33.3% |

These selected results come from an assistant-led source review. The evaluation enabled answer review, which the web app leaves off by default. Cross-paper comparisons and chart readings still need careful checking. [All eight categories, retrieval results and limitations →](docs/evaluation.md)

## Project origins

Built on [CoreCoder 0.15.0](https://github.com/he-yufeng/CoreCoder/tree/c15b392b9af3a32e055bcb4b9e2b0da1c0e4bf38) by Yufeng He, under the [MIT license](LICENSE). FigItOut adds the [paper research pipeline](corecoder/rag/), evidence checks, web app and [evaluation tools](examples/research/). The original agent loop, model interface and tool infrastructure come from CoreCoder.

The Python package keeps its upstream name `corecoder`. The research commands `figitout` and `evidencedesk` share an entry point. Install from this checkout in a separate environment.

<details>
<summary>Development and source inventory</summary>

```bash
python -m pip install -e ".[dev,rag,local,pdf,web]"
python -m pytest tests -q
```

[![CoreCoder engine size](https://img.shields.io/badge/engine-1532_LoC-176d63)](corecoder/agent.py)

Python package inventory including the upstream engine and the research extension, verified by [tests](tests/test_core.py) — 48 files, 10,155 physical lines, 8,937 net lines.

</details>
