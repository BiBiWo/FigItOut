<div align="center">

<img src="assets/figitout.svg" alt="FigItOut — Read the paper. Follow the evidence." width="100%">

**[中文](README_CN.md) · [Demo](#demo) · [Quick start](#quick-start) · [Architecture](#architecture) · [Project structure](#project-structure)**

</div>

# FigItOut

**FigItOut helps you read papers and check the answers against the original pages.** Ask about an experiment, follow up on a result, or compare several papers in your library. Open a citation to see the passage, table, or figure beside the conversation.

We built FigItOut’s **agent harness** on [CoreCoder](https://github.com/he-yufeng/CoreCoder), a Claude Code–style coding agent. We kept its agent loop, tool calling, and context management, then added paper search, figure and table reading, and citation checks. See [What we built on CoreCoder](#what-we-built-on-corecoder) for details.

## Demo

We tried two questions about the EMCAD paper. “Do B0 and B2 use the same encoder?” Then, “Did every score go up with B2?”

The mean went up, but the SP score dropped from 92.66% to 92.17%. In the demo, you can see both numbers in the table next to the answer.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/workspace.png">
  <img src="assets/demo.gif" alt="Ask about two encoders, follow up on the results, then open the cited PDF page beside the conversation." width="100%">
</picture>

Recorded in the local web app with scripted replies. The app searched the sample, checked citations, and opened the PDF page during the recording.

## What you can do

- **Find a passage.** Search text-based PDFs, Markdown, and QASPER JSON. Limit the search to a paper, read neighboring paragraphs, or start with a summary and ask about a specific method.
- **Read a figure.** Locate a page by its caption, page number, or text. A vision model can inspect the page or a predefined crop. The web app shows the image alongside the interpretation.
- **Pick up where you left off.** Restore a session, compact a long conversation, or save preferences and research notes in SQLite. Notes guide future questions. Citations still point to the papers.
- **Plan a longer investigation.** Review a plan before approving it. The web app shows tasks, tool activity, and usage as the agent works. You can switch between configured models on the next turn.
- **Compare approaches.** Choose fixed retrieval or let the agent decide what to read. The CLI's `compare` command runs the same question both ways. The experimental `team` command assigns one researcher to each of two papers, then passes their findings to a synthesizer and a verifier.

## Quick start

### Find a page without an API key

Use Python 3.11 in a fresh environment. These commands work on macOS and Linux. The first run may download tokenizer data.

```bash
git clone https://github.com/BiBiWo/FigItOut.git
cd FigItOut
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[rag]"
figitout ingest examples/emcad-synapse.pdf --backend offline --index .evidencedesk/emcad-demo
figitout search "encoder variants" --mode bm25 --top-k 1 --backend offline --index .evidencedesk/emcad-demo
```

Look for `"page": 1` to find the two encoders. Change the query to `"spleen Dice"` to find the table on page 2. This example uses BM25 for keyword search and a lightweight hash index, so you can skip the embedding model download.

### Open the web app

Use the same environment. The copy command preserves an existing `.env` file.

```bash
python -m pip install -e ".[rag,local,pdf,web]"
cp -n .env.example .env
```

Set `EVIDENCEDESK_API_KEY`, `EVIDENCEDESK_BASE_URL`, and `EVIDENCEDESK_MODEL` in `.env` for an OpenAI-compatible service with tool calling. List additional chat models on the same endpoint in `EVIDENCEDESK_WEB_MODELS`, separated by commas. To use a separate vision model for figures, set `EVIDENCEDESK_VISION_MODEL`.

```bash
figitout ingest examples/emcad-synapse.pdf --structure-only --index .evidencedesk/papers
figitout figures --corpus examples/emcad-synapse.pdf --index .evidencedesk/papers
figitout serve --no-dispatch --index .evidencedesk/papers
```

Open [localhost:8765](http://127.0.0.1:8765) and keep the default model selected. The interface is in Chinese. The first local ingest downloads BGE, which runs on CPU.

**To read your own papers**, replace the sample path in both commands with a directory of text-based PDFs. Include the full collection each time you run `ingest`. It replaces the active index snapshot. Keep the original files in place for page previews. Scanned documents need OCR first.

> [!NOTE]
> The setup above indexes and searches locally. Questions may send passages and page images to your model provider and incur charges. Use papers you can share with that service and keep the app on localhost.

## End-to-end evaluation

The V6 run on November 29, 2026 used an AI-generated evaluation set based on 14 papers. The **200 tasks spanned 240 user turns**. Each of the 180 single-turn tasks and 20 three-turn conversations counted once. Scoring used the final answer in each conversation.

The evaluation used the SJTU API. **Qwen3.8-27B** (`qwen3.8-27b`) interpreted figures and tables, and `qwen` generated text answers.

| Task type | Tasks | Passed | Strict success rate |
|---|---:|---:|---:|
| Single-paper questions | 70 | 56 | 80.00% |
| Multi-turn questions | 20 | 12 | 60.00% |
| Cross-paper questions | 30 | 10 | 33.33% |
| Insufficient evidence and abstention | 20 | 15 | 75.00% |
| Tables | 30 | 25 | 83.33% |
| Architecture diagrams | 15 | 12 | 80.00% |
| Line and bar charts | 10 | 4 | 40.00% |
| Qualitative segmentation figures | 5 | 3 | 60.00% |
| **Total** | **200** | **137** | **68.50%** |

A strict pass required all key points, compliance with the question’s constraints, support from the original text or figures, a valid run status, and valid citations. Automated checks validated citations. An AI assistant reviewed each answer against the text and images the agent read. There was no independent blind human review.

This single-agent run enabled answer review and disabled cross-task memory. The web app disables answer review by default.

## Architecture

[![The research agent reads passages or figures, checks citations, and links the answer to the source page.](assets/architecture.svg)](assets/architecture.svg)

**Why separate search from reading?** A search for “encoder” turns up snippets, but the detail you need might be one paragraph earlier. Before citing one, it calls `read_section` to read the passage. The same rule applies to pages and figure crops. Once the model drafts an answer, FigItOut checks the citation IDs, paper scope, and source versions against what the agent read.

BM25 finds names and abbreviations. BGE and FAISS find passages with similar meanings. Reciprocal rank fusion combines the rankings, with optional cross-encoder reranking. Contextual descriptions can help retrieve a passage, but the citation opens the original text.

### What we built on CoreCoder

| CoreCoder design | How FigItOut uses it |
| --- | --- |
| [Agent loop](corecoder/agent.py) and [model client](corecoder/llm.py) | The model picks a tool, reads the result, and decides what to do next. The research layer resolves follow-ups, rewrites queries, scopes searches, and limits calls, time, and tokens. |
| [Tool interface](corecoder/tools/base.py) and [permissions](corecoder/permissions.py) | Search, passage reading, neighboring text, and figure inspection share a tool interface. Shell access stays off by default. |
| [Context management](corecoder/context.py) and [sessions](corecoder/session.py) | Research sessions also save original questions, read evidence, and source versions. Restoring a session checks for changes to the papers. |
| [Plan mode](corecoder/agent.py), [task lists](corecoder/tools/todo.py), and [hooks](corecoder/hooks.py) | The agent can investigate in read-only mode and wait for approval before continuing. Hooks can inspect tool calls and results. Server-sent events carry progress updates to the browser. |
| [Task dispatch](corecoder/tools/agent.py) | The [research dispatcher](corecoder/rag/runtime.py) reuses parallel scheduling and task dependencies. Each worker gets one paper. The parent must read the original evidence before citing a worker's finding. |
| [MCP](corecoder/mcp.py) and [checkpoints](corecoder/checkpoints.py) | Use permitted external tools or expose an index through the [read-only MCP server](corecoder/rag/mcp_server.py). An opt-in workspace supports undo for the latest file write or edit. |

<details>
<summary>Optional CLI features</summary>

- `figitout ask --session` takes a session file. Use `--plan` to request a plan and `--approve-plan` to continue.
- `--rewrite-query` rewrites searches, `--repair-citations` permits a citation repair attempt, and `--review-answer` adds a model call to check coverage and supporting evidence.
- `figitout memory` manages preferences and notes by owner. The web app can bind a note to a specific version of a paper.
- The quick start disables worker dispatch with `--no-dispatch`. Run [`figitout team`](corecoder/rag/team.py) separately to assign one researcher per paper and have two more agents synthesize and check the answer.
- `--workspace` enables file tools and Bash. Bash runs without OS-level isolation. `figitout undo` cannot reverse shell commands.

</details>

## Project structure

[![The CoreCoder engine lives in corecoder. Paper research, retrieval, and the web app live in corecoder/rag.](assets/structure.svg)](assets/structure.svg)

For the web app, start with [web.html](corecoder/rag/web.html), [web.js](corecoder/rag/web.js), and [web.py](corecoder/rag/web.py). To trace a question, follow [query interpretation](corecoder/rag/nlu.py) → [retrieval](corecoder/rag/index.py) → [research loop](corecoder/rag/research.py) → [citation checks](corecoder/rag/citations.py). See [examples/research](examples/research/) for experiments and [tests](tests/) for regression cases.

<details>
<summary>Browse the main files and directories</summary>

```text
corecoder/                            # Agent engine and research app
├── agent.py / llm.py                 # Tool loop and model client
├── context.py / session.py           # Context and chat history
├── tools/                            # Built-in tools and dispatch
└── rag/                              # Paper research
    ├── cli.py / config.py            # Commands and model settings
    ├── documents.py / pdf.py         # Parsing, chunking and rendering
    ├── embeddings.py / index.py      # Vector cache, SQLite and FAISS
    ├── contextual.py / reranking.py  # Retrieval context and reranking
    ├── nlu.py / memory.py            # Follow-ups, preferences and notes
    ├── research.py / budget.py       # Research loop, budgets and retries
    ├── citations.py / visual.py      # Per-answer citations and visual evidence
    ├── runtime.py / mcp_server.py    # Hooks, tool access and MCP
    ├── delegation.py / team.py       # Subtasks and team research
    ├── web.py / web.html             # FastAPI, SSE and page structure
    ├── web.js / web.css              # Browser interactions and styles
    └── evaluation.py                 # Scoring and evidence checks
examples/research/                    # Dataset and evaluation scripts
eval/                                 # Metric definitions and protocols
tests/                                # Regression tests
assets/                               # Diagrams and demo
```

</details>

## Development

The package keeps the upstream name `corecoder`. Both `figitout` and `evidencedesk` run the research CLI. Install from this checkout.

<details>
<summary>Development and source inventory</summary>

```bash
python -m pip install -e ".[dev,rag,local,pdf,web]"
python -m pytest tests -q
```

[![CoreCoder engine size](https://img.shields.io/badge/engine-1532_LoC-176d63)](corecoder/agent.py)

Python package inventory including the upstream engine and the research extension, verified by [tests](tests/test_core.py) — 50 files, 10,371 physical lines, 9,111 net lines.

</details>
