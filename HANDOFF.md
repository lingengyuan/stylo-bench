# `stylo-bench` v0.6.0 工程交接文档（面向本地 Agent / Colab GPU 续作）

> **当前状态**：CPU 端计算文体学基准、全量公版语料、7 项自动化测试、静态交互式浏览器及 Colab GPU 引导脚本均已跑通并锁定在 `v0.6.0`。下一阶段（`v0.7.0`）直接在本地 Agent + Colab GPU 上推进神经语言模型（LLM）文体法医实验。

---

## 1. 仓库结构与核心文件清单

```text
stylo-bench/
├── HANDOFF.md                          # 本文档（本地 Agent 接手入口）
├── README.md                           # 项目总览与 v0.1–v0.6 结论汇总
├── pyproject.toml / requirements.txt   # 依赖：numpy, scipy, matplotlib, zhconv
├── Makefile                            # 快捷命令（run / test）
├── .github/workflows/ci.yml            # GitHub Actions 自动化测试
├── stylo_bench/
│   ├── __init__.py                     # __version__ = "0.6.0"
│   ├── cli.py                          # 主入口：python3 -m stylo_bench.cli
│   ├── corpora.py                      # 联邦党人 / 红楼三版本解析器
│   ├── features.py                     # 中英文虚词、n-gram、句长节奏提取
│   ├── delta.py                        # Burrows / Cosine / Quadratic Delta
│   ├── changepoint.py                  # 滑动窗口、置换检验、PELT、CUSUM
│   ├── anomaly.py                      # 前80回异常章节定位
│   ├── advanced.py                     # v0.3.0：散文/诗词、滚动扫描、三元LM、外部对照/Impostors、三版本对照
│   ├── extreme.py                      # v0.4.0：旁白/对话、特征敲除/短文本、LZMA NCD、无监督共识网络、《亨利八世》
│   ├── pan_frontier.py                 # v0.5.0：贝叶斯变点后验、字符1-5gram SVM、PAN开放集、前端225维质心导出
│   ├── zhiyan_forensics.py             # v0.6.0：维基文库80回脂本清洗、程高改写剥离、第67回双抄本对决
│   └── benchmark.py                    # 全流程编排，生成 results/benchmark_results.json 与静态图
├── data/raw/
│   ├── pg1404_federalist.txt           # 联邦党人文集（85篇，含12篇争议）
│   ├── pg24264_hongloumeng.txt         # 红楼梦古腾堡#24264（脂程拼接120回）
│   ├── hlm_simplified.txt              # 红楼梦简体通行本（120回，含完整现代引号）
│   ├── hlm_edition3.txt                # 红楼梦1792纯程乙本（120回统一刊印）
│   ├── zhiyan_wikisource_80_raw.json   # 维基文库全80回脂本原始 Wikitext
│   ├── zhiyan_wikisource_80_clean.json # 清洗后纯脂本80回正文 + 4,057条结构化脂批
│   └── controls/
│       ├── pg24032_rulin.txt           # 《儒林外史》
│       ├── pg23863_shuihu.txt          # 《水浒传》
│       └── pg1541_henry_viii.txt       # 莎士比亚×弗莱彻《亨利八世》
├── notebooks/
│   └── stylo_bench_colab_gpu.ipynb     # Colab GPU 一键启动笔记本（Qwen2.5-7B 探针 + QLoRA 交叉熵）
├── results/
│   ├── benchmark_results.json          # 全量结构化评测结果（v0.6.0）
│   ├── hlm_stylistic_curve.png         # 红楼梦120回文体突变主图
│   ├── pca_stylistic_map.png           # 中英文 PCA 文体分布图
│   └── v04_extreme_forensics.png       # v0.4.0 四联图
├── web/
│   └── index.html                      # 单文件离线交互式法医浏览器（含225维实时文本鉴定台）
└── tests/
    └── test_stylo_bench.py             # 7 项端到端与数学不变量单元测试
```

---

## 2. 本地复现与验收命令

```bash
cd stylo-bench
pip install -r requirements.txt

# 1. 跑全套单元测试（预期：Ran 7 tests ... OK，耗时 < 0.2s）
python3 -m unittest discover -s tests -v

# 2. 重跑全量 CPU 基准计算（重新生成 results/benchmark_results.json 与图表，约 45s）
python3 -m stylo_bench.cli
```

---

## 3. 已锁定的 v0.6.0 基线指标（防回归对照表）

新增 GPU 模块或重构代码时，以下基线数字可用于核对零退化：

| 模块 | 核心指标 | v0.6.0 实测值 |
|---|---|---|
| **联邦党人文集（英文整篇）** | Cosine MFW-200 / Char 1-5g SVM 争议 12 篇 | **12/12 (100%)** 归麦迪逊；SVM H/M 10折 CV **96.9%** |
| **《亨利八世》（英文场内换手）** | 17 场 LOO（Cosine / LZMA NCD） | 均 **14/17 (82.4%)**；`III.ii-a=-0.510` → `III.ii-b=+0.182` 场内翻盘 |
| **红楼梦·多视图主断点** | 92虚词 / 双字300 / 三元LM / LZMA NCD | 全部 **第 80 回**（`p=0.001`，`PELT=[80]`） |
| **精确贝叶斯变点后验** | `P(断点=第80回 \| data)` | 虚词 **99.93%**（`log10 BF10=32.55`）；NCD **99.76%**（`35.36`） |
| **高维字符 1–5g 线性 SVM** | 10 折分层 CV | **118/120 (98.33%)**；第64/67/80/81回后40概率：`2.7% / 85.3% / 0.1% / 98.7%` |
| **无监督共识亲缘网络** | 零标签谱二分吻合度 / ARI | **97.5%** / **0.901**；后40回零误判；第67回 **99.6%** 连边归后40 |
| **PAN 开放集验证（300对）** | ROC-AUC / c@1 / Brier | **0.9295** / **0.8563** / **0.1055**；留出「前80 vs 后40」71.0% 判异作者 |
| **纯旁白 vs 纯对话剥离** | 各自独立主断点 | 均 **第 80 回**（`p=0.001`）；纯旁白 LOO **86.7%**，纯对话 **89.2%** |
| **对抗性特征敲除** | 抹除前 65 个最强虚词后 | 主断点仍锁定 **第 80 回**（`p=0.002`，第67回 `Z=+2.38`） |
| **脂本 80 回 vs 纯程乙本** | 程高改写距离 / 换人距离 | `0.0479 / 1.0487` = **4.6%**（相差 22 倍）；抓出伪信号词「得」**93.0%** 系改写 |
| **第 67 回双抄本对决** | 列藏本 vs 程高本 vs 纯程乙本 | 列藏 `Z=+2.71` → 维基程高 `Z=+3.24` → 纯程乙 `Z=+3.84`（第64回 `Z=+0.14`） |

---

## 4. 已踩过的坑与关键约束（避免本地 Agent 重复踩雷）

1. **纯程乙本第 119 回解析边界**：`corpora.py` 的 `load_hongloumeng_chengyi` 最初因 `rest.startswith("中")` 误过滤了「中乡魁宝玉却尘缘」，已修正为 `rest.startswith(("中既", "也", "了"))`，切勿回退。
2. **维基文库脂本两套批语模板 + 第 67 回双节**：维基文库混用 `{{~|...}}` 和 `{{~~|...}}` 两种批语模板，且第 67 回页面同时包含 `==列藏本==` 和 `==程高本==` 两节，已在 `zhiyan_forensics.py` 拆干净，复用 `data/raw/zhiyan_wikisource_80_clean.json` 即可。
3. **繁体/简体对齐**：维基文库为繁体、纯程乙本为简体，必须统一走 `zhconv.convert(..., "zh-cn")` 再提特征，否则会产生严重编码假信号。
4. **类别不平衡中心化**：《亨利八世》（6 场莎士比亚 vs 11 场弗莱彻）做 LOO Cosine Delta 时，必须在每一折内取两类均值中点 `0.5 * (mu_S + mu_F)` 中心化，否则大类会把原点拉偏。
5. **古腾堡错误编号**：PG #27119 是《比目鱼》而非《儿女英雄传》，已移除；当前外部对照为已核验的 PG #24032（《儒林外史》）和 PG #23863（《水浒传》）。
6. **「得」是版本改写伪信号**：做 GPU 或特征解释时，注意「得」的跃升 93% 来自程乙本统一改字，真正可靠的语言学标志是「笑道、方、皆、怎么、已经、么、咧」。

---

## 5. 下一阶段（v0.7.0 Colab GPU）推荐执行路线

建议在本地 Agent 中直接按以下四步推进，把神经语言模型结果无缝并回 `stylo-bench`：

1. **跑通零微调基线（约 2 分钟，Colab T4）**：
   - 运行 `notebooks/stylo_bench_colab_gpu.ipynb` 前 4 个 Cell，提取 `Qwen/Qwen2.5-7B`（4-bit NF4）第 16 层隐藏状态做 10 折线性探针。
   - **升级建议**：做一次 **Multi-Layer Probing Sweep（第 4、8、12、16、20、24、28 层）**，对比浅层（词汇/句法）与深层（语义/主题）在第 64/67/80/81 回的表现差异。
2. **跑满防泄漏 QLoRA 因果语言模型交叉熵（ContextLab LLM-Stylometry 路线）**：
   - 用严格 5 折或 10 折分层切分，在每一折上用 4-bit QLoRA 分别微调 `Model_Pre80` 与 `Model_Post80`，计算留出回的 `ΔNLL = NLL(Pre80) - NLL(Post80)`（单位 `bits/token`）。
   - **防主题作弊对照（极重要）**：在微调和评测前，把主要人名（宝玉、黛玉、宝钗、贾母、凤姐、贾政、袭人、晴雯等）统一替换为 `<PERSON>`，重跑一遍 `ΔNLL`，验证 LLM 捕捉的是纯文体而非“后40回晴雯下线、贾政戏份变多”的剧情线索。
3. **跨语种 GPU 黄金集复核**：
   - 用同一套 QLoRA / 隐藏层探针脚本在 `data/raw/controls/pg1541_henry_viii.txt`（17 场）和 `data/raw/pg1404_federalist.txt`（12 篇争议）上跑一遍，验证神经方法在英文已知真值上的准确度是否确实超越 `v0.5.0` 的字符 1–5 gram SVM（`96.9%` / `12/12`）。
4. **回写结果并扩展前端与测试**：
   - 将 GPU 产出按统一 schema 写入 `results/benchmark_results.json` 的 `hongloumeng.v07_gpu_neural` 字段（包含 `layer_sweep`、`qlora_nll_curve`、`masked_person_nll_curve`、`ch67_liezang_vs_chengyi_nll`）。
   - 在 `web/index.html` 增加 `data-tab="gpu"` 面板与「CPU 统计范式 vs GPU 神经范式」总排行榜，并在 `tests/test_stylo_bench.py` 补齐 `test_v07_gpu_neural_forensics`。
