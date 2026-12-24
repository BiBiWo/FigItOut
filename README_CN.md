<div align="center">

<img src="assets/figitout.svg" alt="FigItOut — Read the paper. Follow the evidence." width="100%">

**[English](README.md) · [网页演示](#网页演示) · [快速开始](#快速开始) · [系统架构](#系统架构) · [项目结构](#项目结构)**

</div>

# FigItOut

**FigItOut 是一款论文阅读助手。** 你可以拿一篇论文追问实验细节，也可以把几篇论文放在一起比较。读到想核实的数字，点一下「查看依据」，原文和 PDF 页面就会出现在对话旁边。

我基于 Claude Code 风格的编程智能体 [CoreCoder](https://github.com/he-yufeng/CoreCoder) 搭建了 FigItOut 的 **Agent Harness**。这套框架沿用了 CoreCoder 的主循环、工具调用和上下文管理机制等，并加入了论文检索、图表阅读和引用校验。详见下文[《沿用了 CoreCoder 的哪些设计》](#沿用了-corecoder-的哪些设计)。

## 网页演示

拿 EMCAD 这篇论文试试。先问「B0 和 B2 用的是同一个编码器吗？」再追问「那换成 B2，表里的分数都提高了吗？」

只看平均分，B2 确实更高。点开表格对照一下，SP 这一项却从 92.66% 降到了 92.17%。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/workspace.png">
  <img src="assets/demo.gif" alt="先问两版模型用了什么编码器，再追问实验结果，最后点开引用，在对话旁边查看 PDF 原页。" width="100%">
</picture>

动图录自本地网页。两轮回答用了预设文本，检索、引用校验和 PDF 预览走的都是实际流程。

## 能做什么

- **在论文里找答案。** 支持带文字层的 PDF、Markdown 和 QASPER JSON。可以先让助手概括论文，再针对某个方法追问，看看作者在前后几段里是怎么解释的。
- **读图和表。** 按图注、页码或页面文字定位，交给视觉模型看整页或预先选好的区域。网页把原图和模型解读分开展示。
- **把读过的内容留下来。** 可以恢复会话、压缩较早的对话，也可以把偏好和研究笔记存进 SQLite。比如保存「比较方法时列出训练成本」，下次开新会话也能沿用这个偏好。
- **跟进复杂问题。** 可以先看研究计划，确认后再执行。网页会显示任务清单、调用进度和用量，追问时也能切换已配置的模型。
- **对照不同的回答方式。** 网页可以选择固定检索流程或让 Agent 自主搜索。命令行的 `compare` 用同一问题分别跑两种方式，`team` 则让两名研究员各读一篇论文，再分别交给综合者和核查者。

## 快速开始

### 先搜一页，不用 API 密钥

以下命令适用于 macOS 和 Linux，推荐 Python 3.11。首次运行可能需要联网下载分词器数据。

```bash
git clone https://github.com/BiBiWo/FigItOut.git
cd FigItOut
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[rag]"
figitout ingest examples/emcad-synapse.pdf --backend offline --index .evidencedesk/emcad-demo
figitout search "encoder variants" --mode bm25 --top-k 1 --backend offline --index .evidencedesk/emcad-demo
```

结果里的 `"page": 1` 对应两版模型的编码器。把搜索词换成 `"spleen Dice"`，就能找到第 2 页的对照表。这个小例子用 BM25 搜关键词，建库时用哈希向量，无需下载语义模型。

### 启动网页

继续使用刚才的虚拟环境。下面会安装本地向量模型和网页所需的依赖，已有的 `.env` 会保留。

```bash
python -m pip install -e ".[rag,local,pdf,web]"
cp -n .env.example .env
```

在 `.env` 填写模型服务的密钥 `EVIDENCEDESK_API_KEY`、接口地址 `EVIDENCEDESK_BASE_URL` 和主模型名 `EVIDENCEDESK_MODEL`。服务需要兼容 OpenAI 接口，主模型需要支持工具调用。同一服务支持多个对话模型时，可以在 `EVIDENCEDESK_WEB_MODELS` 里填入额外的模型名，用英文逗号分隔。要读图，可以用 `EVIDENCEDESK_VISION_MODEL` 单独指定视觉模型。

```bash
figitout ingest examples/emcad-synapse.pdf --structure-only --index .evidencedesk/papers
figitout figures --corpus examples/emcad-synapse.pdf --index .evidencedesk/papers
figitout serve --no-dispatch --index .evidencedesk/papers
```

打开 [localhost:8765](http://127.0.0.1:8765)，选「默认」模型，就能试试上面的两个问题。首次建库会下载 BGE，CPU 即可运行。

想读自己的论文时，把前两条命令里的 PDF 路径都换成论文目录。每次 `ingest` 会用这次指定的全部文件重建当前索引，请保留 PDF 原件，方便预览原页。扫描件需要先做 OCR。

> [!NOTE]
> 以上配置在本地建库和检索。提问时，模型服务可能收到相关段落和页面图像，并按用量收费。请只导入允许发给该服务的资料，网页保持本机访问。

## 端到端评测

2026 年 11 月 29 日的 V6 实验使用基于 14 篇论文的 AI 合成评测集，共 **200 项任务、240 轮交互**。其中 180 项为单轮任务，20 项为三轮对话。每段对话按最后一轮的综合回答计一次分。

本次评测通过上海交通大学（SJTU）API 调用 **Qwen3.8-27B**（`qwen3.8-27b`）解读图表，调用 `qwen` 生成文本回答。

| 任务类型 | 任务数量 | 通过数量 | 严格成功率 |
|---|---:|---:|---:|
| 单论文问答 | 70 | 56 | 80.00% |
| 多轮追问 | 20 | 12 | 60.00% |
| 跨论文问答 | 30 | 10 | 33.33% |
| 证据不足与拒答 | 20 | 15 | 75.00% |
| 表格理解 | 30 | 25 | 83.33% |
| 网络结构图理解 | 15 | 12 | 80.00% |
| 曲线图、柱状图理解 | 10 | 4 | 40.00% |
| 定性分割图理解 | 5 | 3 | 60.00% |
| **合计** | **200** | **137** | **68.50%** |

严格通过要求回答覆盖全部必要要点、遵守问题约束、事实有原文或图表支持，并满足运行状态和引用规范。程序检查引用，AI 助手对照已读原文和图像逐题审阅，尚未经过独立人工盲评。

本次单 Agent 实验开启了回答复核，关闭了跨任务长期记忆。网页默认关闭回答复核。

## 系统架构

[![研究 Agent 根据问题检索正文或读取图表，再校验引用并给出带出处的回答](assets/architecture-zh.svg)](assets/architecture-zh.svg)

**为什么要把搜索和阅读分开？** 搜「编码器」能找到相关片段，但关键条件可能写在上一段。Agent 可以继续往前读，只有读过的原文才能用作引用。读图时也会记录实际打开的页面或选区。生成回答后，系统会对照已读记录，检查引用 ID、论文范围和来源版本。

检索时，BM25 擅长找模型名和缩写，BGE 与 FAISS 用来找语义相近的段落。系统用 RRF 合并两路排名，还可以用 Cross-Encoder 精排。给片段加上的检索说明只用于搜索，读者点开引用看到的仍是原文。

### 沿用了 CoreCoder 的哪些设计

| CoreCoder 的设计 | FigItOut 怎么用 |
| --- | --- |
| [Agent 主循环](corecoder/agent.py) 与 [模型接口](corecoder/llm.py) | 模型选择工具，拿到结果后再决定下一步。研究层加入了指代消解、查询改写和论文范围控制，也给请求次数、工具调用、时间和 Token 设了上限。 |
| [工具协议](corecoder/tools/base.py) 与 [权限](corecoder/permissions.py) | 搜索、读原文、读相邻段落和看图都用同一套工具接口。默认论文问答不开放终端。 |
| [上下文管理](corecoder/context.py) 与 [会话保存](corecoder/session.py) | 研究会话另存原始问题、已读证据和来源版本。重新打开会话时会检查原文有没有变化。 |
| [计划模式](corecoder/agent.py)、[任务清单](corecoder/tools/todo.py) 和 [Hooks](corecoder/hooks.py) | 先做只读调查，用户批准后继续执行。工具调用前后可以接入自定义检查，网页通过 SSE 更新进度。 |
| [子任务调度](corecoder/tools/agent.py) | [研究派发器](corecoder/rag/runtime.py) 沿用任务依赖和并行调度，每个子任务只查指定论文。子任务返回的线索需要主 Agent 重新读原文才能引用。 |
| [MCP](corecoder/mcp.py) 与 [文件检查点](corecoder/checkpoints.py) | 可以接入授权的外部工具，也可以让其他客户端通过[只读 MCP 服务](corecoder/rag/mcp_server.py)搜索这个论文库。显式启用工作区后，可以撤销最近一次文件写入或编辑。 |

<details>
<summary>命令行里的可选功能</summary>

- `figitout ask --session` 指定会话文件，`--plan` 和 `--approve-plan` 分别用于拟定和批准计划。
- `--rewrite-query` 开启查询改写，`--repair-citations` 允许尝试修订引用，`--review-answer` 额外检查回答是否覆盖了问题。复核会消耗模型调用次数。
- `figitout memory` 管理偏好和笔记。不同用户的记录分开保存。网页还能把笔记绑定到某一版论文。
- `--no-dispatch` 关闭子任务派发，快速启动使用了这个选项。要让两个研究员分读论文，再由综合者和核查者复查，可单独运行 [`figitout team`](corecoder/rag/team.py)。
- `--workspace` 会启用文件工具和 Bash。Bash 没有操作系统级隔离，`figitout undo` 也无法撤销终端命令造成的外部变更。

</details>

## 项目结构

[![FigItOut 目录，核心引擎在 corecoder，论文研究功能在 corecoder/rag](assets/structure-zh.svg)](assets/structure-zh.svg)

想改网页，先看 [web.html](corecoder/rag/web.html)、[web.js](corecoder/rag/web.js) 和 [web.py](corecoder/rag/web.py)。想看一个问题怎么找到原文，沿着 [查询理解](corecoder/rag/nlu.py) → [检索](corecoder/rag/index.py) → [研究流程](corecoder/rag/research.py) → [引用校验](corecoder/rag/citations.py) 读。实验脚本在 [examples/research](examples/research/)，测试用例在 [tests](tests/)。

<details>
<summary>展开主要目录和文件说明</summary>

```text
corecoder/                            # Agent 引擎与论文应用
├── agent.py / llm.py                 # 主循环与模型接口
├── context.py / session.py           # 上下文与会话
├── tools/                            # 通用工具与任务派发
└── rag/                              # 论文研究
    ├── cli.py / config.py            # 命令与模型配置
    ├── documents.py / pdf.py         # 解析、分块与页面渲染
    ├── embeddings.py / index.py      # 向量缓存、SQLite 与 FAISS
    ├── contextual.py / reranking.py  # 检索上下文与精排
    ├── nlu.py / memory.py            # 追问、偏好与笔记
    ├── research.py / budget.py       # 问答流程、请求预算与重试
    ├── citations.py / visual.py      # 逐轮引用校验与图表读取
    ├── runtime.py / mcp_server.py    # Hooks、工具权限与 MCP
    ├── delegation.py / team.py       # 子任务与多角色协作
    ├── web.py / web.html             # FastAPI、SSE 与页面结构
    ├── web.js / web.css              # 网页交互与样式
    └── evaluation.py                 # 评分与证据核对
examples/research/                    # 数据构建与评测脚本
eval/                                 # 指标定义与评测协议
tests/                                # 回归测试
assets/                               # 架构图与演示动图
```

</details>

## 本地开发

<details>
<summary>安装开发依赖并运行测试</summary>

Python 包名沿用 `corecoder`，`figitout` 和 `evidencedesk` 指向同一研究入口。请从本仓库安装。

```bash
python -m pip install -e ".[dev,rag,local,pdf,web]"
python -m pytest tests -q
```

</details>
