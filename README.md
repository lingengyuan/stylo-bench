# stylo-bench：开源计算文体学法医基准（v0.7.0）

> 在线交互式法医浏览器（GitHub Pages）：**https://lingengyuan.github.io/stylo-bench/**

一个可完全离线复现的开源计算文体学法医基准：以《联邦党人文集》（85 篇，12 篇争议）和莎士比亚×弗莱彻《亨利八世》（17 场）为英文真值基准，对《红楼梦》120 回四套底本（古腾堡 #24264、简体通行本、1792 纯程乙本、维基文库全 80 回脂本）与两部外部明清白话小说（《儒林外史》《水浒传》），完成 **CPU 统计范式 × 中文强预训练 LLM（`Qwen2.5-7B`）× 英文主导无记忆断层 LLM（`Meta-Llama-3.1-8B`）** 的三方交叉验证。

---

## 核心实证总览（v0.1–v0.7.0）

| 范式 / 模型 | 红楼梦 120 回准确率 / AUC | 主断点（置换 / PELT / 贝叶斯） | 第 64 / 67 / 80 / 81 回信号 | 英文真值（联邦党人 / 亨利八世） |
|---|---:|---|---|---|
| CPU · 92 维虚词 Cosine Delta | 87.50% / 0.9941 | `80 / [80] / 80` (`P=99.93%`) | 第64中性；第67 `Z=+3.31` | 联邦党人 `12/12`；亨利八世 `14/17` |
| CPU · 字符三元 LM / LZMA NCD | 95.0% / 95.83% | `80 / [80] / 80` (`P=99.76%`) | 第67 `Z=+2.95 / +4.35` | 亨利八世 NCD `14/17`（`III.ii-a/b` 全中） |
| CPU · 字符 1–5g 线性 SVM | 98.33% (118/120) / 0.9994 | `80` | `2.7% / 85.3% / 0.1% / 98.7%` | 联邦党人 **`96.9% / 12/12`** |
| CPU · 零标签共识亲缘网络 | 97.5% (`ARI=0.901`) | 后 40 零误判 | 第67 `99.6%` 连边归后 40 | — |
| GPU · `Qwen2.5-7B` 冻结探针 `L4`（原始 / `<PERSON>`遮盖） | **99.17%** / 98.33% | `80 / [80] / 80` (`P=100%`) | 遮盖后第67 `99.5%`、第80 `0.1%` | 联邦党人 `92.3% (10/12)`；亨利八世 `15/17` |
| GPU · `Qwen2.5-7B` 5 折 QLoRA `ΔNLL`（原始 / 遮盖） | **99.17%** (`AUC=1.000`) / 98.33% | `80 / [57,80] / 80`（`57` 系熟悉度） | 原始仅第67异常（`+0.0118`） | — |
| GPU · `Meta-Llama-3.1-8B` 冻结探针（`L4` 原始 / `L12` 遮盖） | 98.33% / 98.33% | `80 / [80] / 80` (`P=100%`) | 零 `NLL_base` 断层下仍锁定第80回 | 联邦党人 `92.3% (11/12)`；亨利八世 **`L12 16/17 (AUC=1.00)`** |
| GPU · `Meta-Llama-3.1-8B` 5 折 QLoRA `ΔNLL`（原始 / 遮盖） | **99.17% / 99.17%** (`119/120`) | **唯一 `[80]`**（`P=98.9% / 98.4%`） | 原始与遮盖均仅第67为正（`+0.025 / +0.020`），第64稳负（`-0.047 / -0.044`） | 联邦党人 QLoRA `0/12`（14篇少数类过拟合反例） |

---

## v0.7.0 神经法医与混杂审计关键发现

1. **三方交叉剥离预训练背书污染**：
   - `Qwen2.5-7B` 零样本 `NLL_base` 在**第 54 回**出现明显预训练记忆断层（前 80 回 `2.964` vs 后 40 回 `4.159`，`log10 BF10 = +23.28`），与 `ΔNLL` 相关 `r = +0.726`；但 OLS 线性回归剔除 `NLL_base` 趋势后，残差 `ROC-AUC` 仍达 **`0.9075`**，主断点依然锁定**第 80 回**（`P(80)=81.1%`，`log10 BF10=14.74`），且第 80/81 回跨界方向与 `NLL_base` 相反（`4.079 → 3.949`）。
   - 切换英文主导、无记忆断层的 `Meta-Llama-3.1-8B`（`NLL_base` 前 80 `4.461` vs 后 40 `4.363`，`log10 BF10 = -1.0`，20 回块均值水平）后，Qwen 上的次断点（`57`）、幅度不对称（`2.04–4.05x → 1.22x`）及第 67 回跨底本倒挂**全部消失**；原始与 `<PERSON>` 遮盖 5 折 QLoRA 均达 **`99.17%`（119/120）**、`PELT = [80]`，与 Qwen 120 回 `ΔNLL` 跨家族相关 **`r = 0.875`**。
2. **第 67 回三抄本跨范式收敛**：
   - CPU 92 维虚词（v0.6.0）：列藏本 `Z=+2.71` → 维基程高本 `Z=+3.24` → 纯程乙本 `Z=+3.84`（第 64 回 `Z=+0.14`）。
   - `Llama-3.1-8B` 5 折留出 QLoRA（相对前 80 回均值）：**列藏本 `+3.16σ (-0.0070)` → 维基程高本 `+4.31σ (+0.0162)` → 纯程乙本 `+4.74σ (+0.0246)`**；Qwen 分块定位亦显示列藏本第 67 回仅首块承接第 66 回为负（`-0.037`），后 7 块全正。
3. **6 组捷径消融全部未击穿**（`Qwen2.5-7B L4` 10 折 CV）：去标点 `98.33%`、`<PERSON>`+去标点 `98.33%`、`<PERSON>`+去章回套话 `98.33%`、去诗词纯散文 `99.17%`、纯旁白 `99.17%`、纯对话 `97.50%`。
4. **明确记录的方法论边界**：
   - 在《红楼梦》120 回上，GPU 神经模型（`119/120`）相对 CPU 字符 1–5g SVM（`118/120`）仅多修对第 101 回 1 篇，配对 **McNemar 检验 `p = 1.0`**，无统计显著超越。
   - 前 80 回内部安慰剂（`Ch.1–53 vs Ch.54–80`）在高维冻结表征上仍有 `AUC 0.90–0.96`，证明单看二分类准确率不足以定案，必须联合变点后验与无预训练基线。
   - 《联邦党人》51 vs 14 篇极小样本不均衡下，统一 60 步 QLoRA 导致少数类适配器严重过拟合（`0/12`），短文小样本场景优先用字符 SVM（`12/12`）或浅层冻结探针（`L4 11/12`）。

---

## 快速复现

### 环境要求

- Python `>= 3.10`
- CPU 基准依赖：`numpy`、`scipy`、`matplotlib`、`requests`、`zhconv`（见 `requirements.txt` 与 `pyproject.toml`）
- Colab GPU 扩展依赖：`torch`、`transformers`、`peft`、`bitsandbytes`、`accelerate`、`scikit-learn`

### 本地安装与运行

```bash
make install
make run     # 跑全量 CPU 基准并自动合入 results/v07_*.json，生成 results/benchmark_results.json 与静态图
make test    # 运行 9 项自动化与契约单元测试（耗时 ~0.1s，0 skipped）
open web/index.html
```

校验 Colab GPU 原始产物完整性：

```bash
shasum -a 256 -c results/v07_sha256sums.txt results/v07_llama_sha256sums.txt
```

### Colab GPU 复现

使用 [`notebooks/stylo_bench_colab_gpu.ipynb`](notebooks/stylo_bench_colab_gpu.ipynb)（薄调用 [`stylo_bench/gpu_neural.py`](stylo_bench/gpu_neural.py)），内置 `peft_model.unload()` 跨折隔离、全回均匀分块 `bits/token` 评测、`<PERSON>` 实体遮盖与逐折原子 checkpoint。完整工程交接说明见 [`HANDOFF.md`](HANDOFF.md)。

---

## 仓库结构

```text
stylo-bench/
├── stylo_bench/
│   ├── cli.py / benchmark.py       # 主入口与全流程编排（含 v0.7 缓存结果自动审计合入）
│   ├── corpora.py / features.py    # 语料解析与中英文特征提取
│   ├── delta.py / changepoint.py   # Delta 距离族、PELT 与置换检验
│   ├── anomaly.py / advanced.py    # v0.1–v0.3：异常定位、散文/诗词、滚动扫描、Impostors、三底本
│   ├── extreme.py / pan_frontier.py# v0.4–v0.5：旁白/对话、NCD、共识网络、亨利八世、贝叶斯/SVM/PAN
│   ├── zhiyan_forensics.py         # v0.6：维基文库80回脂本清洗、程高改写剥离、第67回双抄本
│   ├── gpu_neural.py               # v0.7：多层冻结探针、防泄漏 QLoRA ΔNLL、<PERSON> 遮盖、跨语种评测
│   └── v07_audit.py                # v0.7：校准、配对 Bootstrap、McNemar、NLL_base 残差审计与前端注入
├── notebooks/stylo_bench_colab_gpu.ipynb
├── data/raw/                       # 全部公版语料与外部对照文本
├── results/                        # benchmark_results.json、静态图、v0.7 Qwen & Llama 原始产物与 SHA-256
├── web/index.html                  # 单文件离线交互式法医浏览器（10 个视图，含实时 225 维鉴定台与 GPU 对比）
└── tests/test_stylo_bench.py       # 9 项端到端、数学不变量与 v0.3–v0.7 回归断言
```

## License

MIT — 见 [`LICENSE`](LICENSE)。
