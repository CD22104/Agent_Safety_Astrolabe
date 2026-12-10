[English](README.md) | 中文

# Agent Safety Astrolabe

[Agent Safety Atlas](https://xtra-agent-safety-atlas.pages.dev/) 的一个固定版本，整理成可以直接查询的形式，给 LLM agent 用，也给想拿数据的人用。Agent Safety Atlas 是一个经过筛选整理的论文库，收的是 AI agent 安全与安保方向的研究。

**版本 R078.1**：6,686 篇，收录截止到 **2026-11-25**（按首次记录日期）；标了 8 个大类下的 19 个主题和 6 种论文形式，分成 248 个 thread（主题内部的聚类）；链接了 2,489 个开源资源（代码、数据集、模型、项目页）、237 个研究团队，以及其中 5,034 篇论文用到的模型。R078.1 就是 Atlas 的 R078 版（论文和标签都相同），加上了来自 [OpenAlex](https://openalex.org) 的 55,641 条论文之间的引用关系和每篇论文的被引次数。
范围：AI agent 的安全与安保研究，包括数字 agent，以及由学习到的策略或基础模型驱动的具身、物理世界 agent；泛泛的 LLM 安全工作只有在有具体的 agent 场景、能力、风险、评测或缓解手段时才收。

这个仓库放代码和文档。数据在 [Release 附件](https://github.com/CD22104/Agent_Safety_Astrolabe/releases)里，不进 git。

## 三种用法

| 用法 | 适合 | 需要 |
|---|---|---|
| **Skill**（`astrolabe-R078.1-skill.tar.gz`） | 能运行命令的 agent，例如 Claude Code：读 `SKILL.md`，按问题类型选一页打法，运行 `scripts/atlas <命令> '<json>'`。说明最详细：告诉 agent 怎么搜、怎么读、怎么引用。 | Python 3.10+ 和 numpy |
| **本地 MCP 服务**（同一个 skill 包） | 希望把 Atlas 当工具（`search`、`list`、`get` 等）来调用、而不是运行命令的 MCP 客户端。在你自己的电脑上通过 stdio 运行，不需要任何托管服务。用 Claude Code 试过；Claude Desktop 还没试过。 | Python 3.10+ 和 numpy |
| **裸文件**（`astrolabe-R078.1-raw.tar.gz`） | 自己写代码或做分析：JSON lines、CSV 和 NumPy 文件，用论文 id 关联，附一份逐个字段说明的 README。不带查询引擎。 | 能读 JSON 就行 |

三种用法的 `data/` 目录完全相同。在我们的测试里，三种用法的答题效果没有分出高下。

## 用了它有什么不同

下面的数都是用一个模型（Claude Opus 5.5）在少量题目上量的，只能当作参考，不是基准测试。

- **引用更贴原文。** 8 道调研题，每种设置各答一次，逐条核对回答里的引用和数字：只上网的 agent 有 85%（144/169）和原文完全对得上，用了 Atlas 的三种做法是 90% 到 95%；明显引错的，只上网有 2 条，用了 Atlas 的是 0 条。
- **更多有出处的观点。** 4 道开放题（上周进展、密码泄漏、反直觉发现、事故场景），由一个模型把每份回答拆成独立观点（不告诉它每份回答出自哪种设置）：只上网约 90 条，用了 Atlas 的 113 到 126 条；用了 Atlas 的三组各有 80 到 94 条是只上网的回答里没有的，其中约 70 到 80 条给了出处。
- **找到更多核心论文，加上网最好。** 给 4 道找文献的题各找了人写的综述或 SoK（共 9 篇），从它们引用的论文里挑出每题的核心论文，共 49 篇。其中 3 道题（49 篇里的 34 篇），每种设置各答 2 遍，共 68 次机会：只上网找到 16 次，只用 Atlas 24 次，Atlas 加上网 27 次。
- **库本身。** 这 4 道题的 49 篇核心论文，库里收了 47 篇（96%）。随机抽 100 条记录对照原文，标题、日期、摘要各错 1 到 2 条。
- **评出来的质量。** 另一个模型给 8 道调研题各自的四种回答排名（不告诉它每份回答出自哪种设置）：只上网的回答有 6 道排最后。

## 安装

1. 下载这个版本的附件并核对：

   ```bash
   sha256sum -c SHA256SUMS
   ```

2. 解压，然后取 `search` 按意思匹配时用的小文本模型（[BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5)，MIT，133 MB）。它不在附件里；脚本从模型的原始发布地址按固定版本下载，并用 `data/MANIFEST.json` 里的哈希核对：

   ```bash
   tar -xzf astrolabe-R078.1-skill.tar.gz          # 得到 atlas/
   python3 atlas/scripts/fetch_text_model.py atlas/data
   ```

   裸文件：`tar -xzf astrolabe-R078.1-raw.tar.gz`，再运行 `python3 atlas-R078.1-raw/fetch_text_model.py atlas-R078.1-raw/data`（只有想用同一个模型编码新文本时才需要）。

3. **Skill。** 把 `atlas/` 放到 agent 找 skill 的地方，Claude Code 是 `~/.claude/skills/atlas/`（所有项目）或 `.claude/skills/atlas/`（单个项目）。确认能运行：

   ```bash
   python3 ~/.claude/skills/atlas/scripts/atlas info
   ```

   第一次调用会核对数据文件，并在 `~/.cache/atlas-skill/` 里建一个本地数据库（`ATLAS_CACHE_DIR` 可以换位置），只需几秒，之后不再重建。

4. **本地 MCP 服务。** skill 包放好以后（用绝对路径；Python 没有 numpy 时可以让 `uv` 提供）：

   ```bash
   claude mcp add --scope user atlas -- /abs/path/to/python3 /abs/path/to/atlas/scripts/atlas-mcp
   # 或者：claude mcp add --scope user atlas -- /abs/path/to/uv run --no-project --with numpy python /abs/path/to/atlas/scripts/atlas-mcp
   ```

   其他客户端和细节见 [atlas-query/MCP.md](atlas-query/MCP.md)（英文）。

5. **从这个仓库运行**（开发用）：`cd atlas-query && uv sync`，然后 `ATLAS_DATA_DIR=/abs/path/to/atlas/data uv run pytest -q` 在公开数据上跑测试。

## 筛多少篇候选

skill 的 `search` 接收对要找的东西的几种说法，返回一份待读的候选清单；`size` 决定清单多长。在这份公开数据上实测：

| `size` | 清单里的论文数 | 核心论文在清单里的比例 | 带一句话内容的清单大小 |
|---|---|---|---|
| `quick` | 100 | 37%（15% 到 59%） | 约 34 KB |
| `standard`（默认） | 约 490 | 81%（62% 到 88%） | 约 165 KB |
| `full` | 约 1,540 | 96%（91% 到 100%） | 约 520 KB |

怎么量的、说明不了什么：上面说的那 3 道找文献的题和它们的 34 篇核心论文（从人写的综述引用的论文里挑的）；每个问题用 12 组说法，都是 agent 在看到任何结果之前写的（共 408 个「论文 × 说法组」）。比例说的是核心论文**在不在候选清单里**，不是最终回答有没有引用它：agent 还要读清单、把论文挑出来，而一篇短综述不管清单多长都只引 20 到 30 篇。括号里是不同说法组之间的范围。`expand` 会再加上与关键词结果最相似的论文，以及与排在最前的论文有引用关系的论文：三档分别是 44%、90%、98%，清单约 100、840、2,160 篇。

skill 的 `SKILL.md` 会让 agent（或你）在开始前先定三件事：筛多少候选、要不要加上网搜索、交付什么（短综述、完整清单，或带定义的数字）。默认是 `standard`、加上网、短综述。

## 许可

- 代码（`atlas-query/`、`atlas-skill/`、`scripts/`）：[MIT](LICENSE)。
- 数据：Atlas 自己整理的内容用 CC BY 4.0；收进来的每篇摘要沿用其来源的许可（arXiv 元数据是 CC0 1.0，ACL Anthology 和 PMLR 是 CC BY 4.0），照抄摘要的小结沿用该摘要的许可；引用关系和被引次数来自 OpenAlex（2026-12-11 获取），是 CC0 1.0（[关于 OpenAlex](https://openalex.org/about)）。其中 374 篇摘要是论文的 arXiv 记录或 PMLR 页面上的文本，替换了 Atlas 原来记录、但不能公开的文本；一位作者的邮箱已删去。详见 [DATA_LICENSE.md](DATA_LICENSE.md)（英文）；每个包里的 `ABSTRACT_LICENSES.csv` 逐篇列出。

这不是 arXiv 官方项目，也没有得到 arXiv、Semantic Scholar 或这里提到的任何其他来源的背书。

## 如何引用

```bibtex
@misc{agent_safety_astrolabe_r078_1,
  title        = {Agent Safety Astrolabe R078.1: release R078 of the Agent Safety Atlas, with OpenAlex citations},
  author       = {{Agent Safety Atlas contributors}},
  year         = {2026},
  howpublished = {\url{https://github.com/CD22104/Agent_Safety_Astrolabe}},
  note         = {Data cutoff 2026-11-25; citations fetched from OpenAlex on 2026-12-11}
}
```

## 致谢

Atlas 建立在公开的学术元数据之上。感谢 [arXiv](https://arxiv.org) 开放的元数据，感谢 [OpenAlex](https://openalex.org) 提供这个版本里的引用关系和被引次数，感谢 [Semantic Scholar](https://www.semanticscholar.org) 提供 Atlas 网站使用的引用数据（这里没有再分发），感谢 [ACL Anthology](https://aclanthology.org) 和 [PMLR](https://proceedings.mlr.press)，以及 [SPECTER2](https://huggingface.co/allenai/specter2) 和 [BGE](https://huggingface.co/BAAI/bge-small-en-v1.5) 的作者。
