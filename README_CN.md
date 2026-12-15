<div align="center">

<img src="assets/figitout.svg" alt="FigItOut 抠图者，读论文，查证据" width="100%">

**[English](README.md) · [快速开始](#快速开始) · [网页问答](#网页问答) · [工作原理](#工作原理) · [评测结果](#评测结果)**

</div>

# FigItOut · 抠图者

**读图像分割论文时，点开引用就能核对原文、表格和图像。** FigItOut 支持多轮追问，已在 14 篇分割论文上完成评测。

> 在 Synapse 多器官分割任务上，PVT-EMCAD-B2 的平均 Dice 比 B0 高，脾脏分割也更好吗？

**没有。** 平均 Dice 从 81.97% 升到 83.63%，但脾脏的 Dice 从 92.66% 降到 92.17%，**下降了 0.49 个百分点**。打开 [EMCAD 论文第 6 页表 2](https://openaccess.thecvf.com/content/CVPR2024/papers/Rahman_EMCAD_Efficient_Multi-scale_Convolutional_Attention_Decoding_for_Medical_Image_Segmentation_CVPR_2024_paper.pdf#page=6)，对照两行模型的平均值和脾脏（SP）列就能核实。

[![FigItOut 网页展示 Synapse 平均 Dice 与脾脏 Dice 对比，右侧是引用的导读原页](assets/workspace.png)](examples/emcad-synapse.pdf)

<sub>截图来自实际网页，回答采用脚本回放。点击「查看依据」打开[两页论文导读](examples/emcad-synapse.pdf)的第 2 页，表中分数取自原论文，差值根据原表计算。</sub>

## 快速开始

先用一次检索验证页码。推荐 Python 3.11，无需模型密钥，首次运行可能需要联网下载分词器数据。

```bash
git clone https://github.com/BiBiWo/FigItOut.git
cd FigItOut
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[rag]"
figitout ingest examples/emcad-synapse.pdf --backend offline --index .evidencedesk/emcad-demo
figitout search "spleen Dice" --mode bm25 --top-k 1 --backend offline --index .evidencedesk/emcad-demo
```

在结果里找 `"page": 2` 和 `Spleen Dice fell by 0.49 points`。把搜索词换成 `"encoder variants"`，可以在第 1 页查到两种模型各自使用的编码器。此处使用轻量哈希索引和 BM25 关键词检索。

## 网页问答

继续在同一个环境里安装本地向量模型、PDF 处理和网页依赖。已有 `.env` 时保留原配置。

```bash
python -m pip install -e ".[rag,local,pdf,web]"
cp -n .env.example .env
```

在 `.env` 中填写兼容 OpenAI 接口的服务配置。主模型需要支持工具调用。

| 变量 | 填写内容 |
| --- | --- |
| `EVIDENCEDESK_API_KEY` | 服务密钥，仅保存在本地 |
| `EVIDENCEDESK_BASE_URL` | 服务商提供的接口地址 |
| `EVIDENCEDESK_MODEL` | 主模型名称 |
| `EVIDENCEDESK_VISION_MODEL` | 读图用的视觉模型，留空时按配置回退 |

```bash
figitout ingest examples/emcad-synapse.pdf --structure-only --index .evidencedesk/papers
figitout figures --corpus examples/emcad-synapse.pdf --index .evidencedesk/papers
figitout serve --no-dispatch --index .evidencedesk/papers
```

打开 **[localhost:8765](http://127.0.0.1:8765)**，使用「默认」模型。首次建库会下载 BGE，在 CPU 上即可运行。要导入自己的论文，把前两条命令中的 PDF 路径都换成只放文字型 PDF 的目录。请保留原件，每次入库都会用所选资料替换该索引的当前快照。

> [!IMPORTANT]
> 以上配置在本地建库和检索。提问时，相关文本和页面图像可能发送到你配置的模型服务，并产生费用。请仅使用允许分享的资料，保持服务在本机运行。

## 工作原理

<picture>
  <source media="(max-width: 640px)" srcset="assets/architecture-zh-mobile.svg">
  <img width="100%" src="assets/architecture-zh.svg" alt="从脾脏 Dice 对比问题到带引用的回答。研究 Agent 按需检索正文、读取图表，再核对证据 ID、论文范围与来源版本。">
</picture>

以 [EMCAD 表 2](https://openaccess.thecvf.com/content/CVPR2024/papers/Rahman_EMCAD_Efficient_Multi-scale_Convolutional_Attention_Decoding_for_Medical_Image_Segmentation_CVPR_2024_paper.pdf#page=6) 为例，Agent 按需阅读正文或图表，也可以结合两者。只有实际读过的材料才会进入证据记录，供系统校验引用。

| 环节 | 可以检查什么 |
| --- | --- |
| [混合检索](corecoder/rag/index.py) | BM25 与 BGE 向量检索分别召回，RRF 融合排名，可选 Cross-Encoder 精排。 |
| [证据校验](corecoder/rag/research.py) | 搜索命中后，Agent 需要实际阅读片段。系统核对引用 ID、论文范围与来源版本。 |
| [图表阅读](corecoder/rag/visual.py) | 原始 PDF 页面或指定区域与视觉模型解读分别展示，方便检查读图错误。 |
| [跨会话记忆](corecoder/rag/memory.py) | SQLite 保存明确写入的偏好与笔记。回答仍需引用论文原文。 |

## 评测结果

V6 在 14 篇图像分割论文、163 页资料上完成 200 个任务，共 240 个用户回合。**137 个任务通过严格检查，成功率为 68.5%**。通过要求同时满足必要要点、问题约束、来源支持、运行状态和引用协议。

| 题型节选 | 通过数 | 成功率 |
| --- | ---: | ---: |
| 表格 | 25 / 30 | 83.3% |
| 单论文文字 | 56 / 70 | 80.0% |
| 结构图 | 12 / 15 | 80.0% |
| 多轮问题 | 12 / 20 | 60.0% |
| 跨论文比较 | 10 / 30 | 33.3% |

评测由助手逐题对照原始证据审阅，未做独立人工盲测。评测开启了回答复核，网页默认关闭。跨篇归属、曲线读数和多轮要求遗漏仍需特别核查。[完整分项和检索实验 →](docs/evaluation.md)

## 项目来源

FigItOut 基于 Yufeng He 的 [CoreCoder 0.15.0](https://github.com/he-yufeng/CoreCoder/tree/c15b392b9af3a32e055bcb4b9e2b0da1c0e4bf38)，保留 [MIT 许可证](LICENSE)。沿用上游 Agent 主循环、模型接口和通用工具机制，新增[论文研究模块](corecoder/rag/)、证据校验、网页和[评测工具](examples/research/)。

Python 包名保留为 `corecoder`，`figitout` 与原研究命令 `evidencedesk` 指向同一入口。建议使用独立虚拟环境，从本仓库源码安装。
