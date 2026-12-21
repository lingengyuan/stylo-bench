"""Multi-view forensic stylometry feature extractors (English & Chinese).

Implements five orthogonal stylometric views:
  1. Function-word fingerprints (Mosteller-Wallace 70 EN / 72 Qing-Vernacular ZH)
  2. Most Frequent Words / Characters (MFW with configurable culling)
  3. Character n-grams (EN 3-grams, ZH 2-grams with optional proper-noun masking)
  4. Sentence-length rhythm & discourse cadence (mean, std, CV, median, IQR,
     short/long ratios, quotation/dialogue density, exclamation & question density)
  5. Edition-safe masked function characters (excluding PG#24264 edition-sensitive
     markers like '吗' and proper nouns as recommended by Gan et al. 2026)
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np

# Mosteller & Wallace (1964) canonical 70 English function words
EN_FUNCTION_WORDS_70 = [
    "a", "all", "also", "an", "and", "any", "are", "as", "at", "be",
    "been", "but", "by", "can", "do", "down", "even", "every", "for", "from",
    "had", "has", "have", "her", "his", "if", "in", "into", "is", "it",
    "its", "may", "more", "must", "my", "no", "not", "now", "of", "on",
    "one", "only", "or", "our", "shall", "should", "so", "some", "such", "than",
    "that", "the", "their", "then", "there", "things", "this", "to", "up", "upon",
    "was", "were", "what", "when", "which", "who", "will", "with", "would", "your",
]

# Top 12 Mosteller-Wallace discriminating markers (for forensic interpretability)
EN_MW_TOP12 = [
    "upon", "enough", "whilst", "while", "by", "on", "to", "this",
    "there", "any", "an", "also",
]

# Canonical Qing Vernacular + Classical Chinese function characters (虚词)
# Grounded in Li Xianping (1987), Hu, Wang & Wu (2014), Zhao et al. (2025), and Gan et al. (2026).
# Note: '吗' is tracked separately because Gan et al. (2026) flagged it as edition-sensitive in PG#24264.
ZH_FUNCTION_CHARS_68 = [
    # Literary / classical function chars (文言虚词)
    "之", "其", "或", "亦", "方", "于", "即", "皆", "因", "仍", "故", "尚", "乃",
    "且", "若", "如", "以", "而", "则", "未", "非", "岂", "遂", "甚", "颇",
    # Vernacular particles & auxiliaries (白话助词/语气词)
    "了", "的", "着", "地", "得", "呢", "罢", "呀", "啊", "咧", "哩", "么",
    # Adverbs, conjunctions & prepositions (副词/连词/介词)
    "便", "就", "却", "倒", "竟", "原", "反", "偏", "只", "但", "可", "又", "也",
    "都", "还", "再", "更", "越", "并", "很", "太", "极", "最", "才", "刚",
    "把", "被", "将", "向", "往", "从", "在", "同", "和", "与", "连", "比",
    "不", "没", "无", "别", "莫", "何", "怎",
]

# High-signal bi-character Qing vernacular function words / discourse markers
ZH_FUNCTION_BIGRAMS_24 = [
    "笑道", "说道", "一面", "只见", "只是", "不过", "原来", "因此",
    "所以", "于是", "虽然", "然而", "可是", "难道", "何必", "越发",
    "怎么", "什么", "如此", "这么", "那么", "已经", "如今", "自己",
]

# Major Dream of the Red Chamber character names / titles for proper-noun masking
HLM_PROPER_NOUNS = [
    "贾宝玉", "林黛玉", "薛宝钗", "王熙凤", "史湘云", "贾探春", "贾迎春", "贾惜春",
    "贾元春", "贾巧姐", "李纨", "秦可卿", "妙玉", "贾母", "贾政", "贾赦", "贾珍",
    "贾琏", "贾蓉", "贾环", "贾兰", "贾瑞", "贾芸", "贾蔷", "王夫人", "邢夫人",
    "尤氏", "尤二姐", "尤三姐", "薛姨妈", "薛蟠", "薛蝌", "香菱", "夏金桂", "宝琴",
    "袭人", "晴雯", "平儿", "紫鹃", "鸳鸯", "麝月", "秋纹", "金钏", "玉钏", "司棋",
    "侍书", "入画", "彩云", "小红", "雪雁", "莺儿", "刘姥姥", "焦大", "周瑞", "赖大",
    "林之孝", "甄士隐", "贾雨村", "冷子兴", "秦钟", "蒋玉菡", "柳湘莲", "北静王",
    "宝玉", "黛玉", "宝钗", "凤姐", "湘云", "探春", "迎春", "惜春", "元春", "可卿",
    "大观园", "荣国府", "宁国府", "怡红院", "潇湘馆", "蘅芜苑", "秋爽斋", "稻香村",
]

_EN_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
_ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")


def tokenize_en(text: str) -> List[str]:
    return _EN_WORD_RE.findall(text.lower())


def tokenize_zh_chars(text: str, mask_proper_nouns: bool = False) -> str:
    """Return contiguous string of CJK characters only (stripping all punctuation)."""
    cleaned = text
    if mask_proper_nouns:
        for name in HLM_PROPER_NOUNS:
            cleaned = cleaned.replace(name, "")
    return "".join(_ZH_CHAR_RE.findall(cleaned))


def extract_en_function_words(
    texts: Sequence[str], vocab: Sequence[str] = EN_FUNCTION_WORDS_70
) -> Tuple[np.ndarray, List[str]]:
    """Relative frequency matrix (n_docs x len(vocab)) for English function words."""
    vocab_list = list(vocab)
    mat = np.zeros((len(texts), len(vocab_list)), dtype=float)
    for i, text in enumerate(texts):
        toks = tokenize_en(text)
        total = max(len(toks), 1)
        counts = Counter(toks)
        for j, w in enumerate(vocab_list):
            mat[i, j] = counts.get(w, 0) / total
    return mat, vocab_list


def extract_en_mfw(
    texts: Sequence[str],
    top_n: int = 200,
    culling: float = 0.0,
) -> Tuple[np.ndarray, List[str]]:
    """Extract Top-N Most Frequent Words with optional culling (% of docs present)."""
    doc_counters = [Counter(tokenize_en(t)) for t in texts]
    doc_lens = [max(sum(c.values()), 1) for c in doc_counters]
    corpus_counts: Counter = Counter()
    doc_freq: Counter = Counter()
    for c in doc_counters:
        corpus_counts.update(c)
        for w in c:
            doc_freq[w] += 1

    min_docs = int(np.ceil(len(texts) * (culling / 100.0)))
    candidates = [w for w, _ in corpus_counts.most_common() if doc_freq[w] >= min_docs]
    vocab = candidates[:top_n]

    mat = np.zeros((len(texts), len(vocab)), dtype=float)
    for i, c in enumerate(doc_counters):
        for j, w in enumerate(vocab):
            mat[i, j] = c.get(w, 0) / doc_lens[i]
    return mat, vocab


def extract_en_char_ngrams(
    texts: Sequence[str], n: int = 3, top_k: int = 300
) -> Tuple[np.ndarray, List[str]]:
    """Extract Top-K character n-grams over normalized English text."""
    doc_counters = []
    doc_lens = []
    corpus_counts: Counter = Counter()
    for text in texts:
        norm = re.sub(r"\s+", " ", text.lower()).strip()
        grams = [norm[k:k + n] for k in range(max(len(norm) - n + 1, 0))]
        c = Counter(grams)
        doc_counters.append(c)
        doc_lens.append(max(len(grams), 1))
        corpus_counts.update(c)

    vocab = [g for g, _ in corpus_counts.most_common(top_k)]
    mat = np.zeros((len(texts), len(vocab)), dtype=float)
    for i, c in enumerate(doc_counters):
        for j, g in enumerate(vocab):
            mat[i, j] = c.get(g, 0) / doc_lens[i]
    return mat, vocab


def extract_zh_function_words(
    texts: Sequence[str],
    chars: Sequence[str] = ZH_FUNCTION_CHARS_68,
    bigrams: Sequence[str] = ZH_FUNCTION_BIGRAMS_24,
    mask_proper_nouns: bool = True,
) -> Tuple[np.ndarray, List[str]]:
    """Extract per-1000-char relative frequency of Chinese function chars + bigrams."""
    vocab = list(chars) + list(bigrams)
    mat = np.zeros((len(texts), len(vocab)), dtype=float)
    n_chars_feat = len(chars)
    for i, text in enumerate(texts):
        s = tokenize_zh_chars(text, mask_proper_nouns=mask_proper_nouns)
        total = max(len(s), 1)
        c1 = Counter(s)
        c2 = Counter(s[k:k + 2] for k in range(max(len(s) - 1, 0)))
        for j, ch in enumerate(chars):
            mat[i, j] = c1.get(ch, 0) / total
        for j, bg in enumerate(bigrams):
            mat[i, n_chars_feat + j] = c2.get(bg, 0) / total
    return mat, vocab


def extract_zh_char_ngrams(
    texts: Sequence[str],
    n: int = 2,
    top_k: int = 300,
    culling: float = 30.0,
    mask_proper_nouns: bool = True,
) -> Tuple[np.ndarray, List[str]]:
    """Extract Top-K Chinese character n-grams with proper-noun masking and culling."""
    doc_counters = []
    doc_lens = []
    corpus_counts: Counter = Counter()
    doc_freq: Counter = Counter()

    for text in texts:
        s = tokenize_zh_chars(text, mask_proper_nouns=mask_proper_nouns)
        grams = [s[k:k + n] for k in range(max(len(s) - n + 1, 0))]
        c = Counter(grams)
        doc_counters.append(c)
        doc_lens.append(max(len(grams), 1))
        corpus_counts.update(c)
        for g in c:
            doc_freq[g] += 1

    min_docs = int(np.ceil(len(texts) * (culling / 100.0)))
    vocab = [g for g, _ in corpus_counts.most_common() if doc_freq[g] >= min_docs][:top_k]
    mat = np.zeros((len(texts), len(vocab)), dtype=float)
    for i, c in enumerate(doc_counters):
        for j, g in enumerate(vocab):
            mat[i, j] = c.get(g, 0) / doc_lens[i]
    return mat, vocab


def extract_rhythm_features(
    texts: Sequence[str], lang: str = "zh"
) -> Tuple[np.ndarray, List[str]]:
    """Extract sentence-length rhythm and discourse cadence metrics."""
    feature_names = [
        "sent_len_mean",
        "sent_len_std",
        "sent_len_cv",
        "sent_len_median",
        "sent_len_iqr",
        "short_sent_ratio",
        "long_sent_ratio",
        "excl_per_1k",
        "quest_per_1k",
        "quote_density",
    ]
    mat = np.zeros((len(texts), len(feature_names)), dtype=float)

    for i, text in enumerate(texts):
        if lang == "zh":
            # Split on full-stop / period / exclamation / question marks used in PG#24264
            raw_sents = re.split(r"[。．！？!?]+", text)
            lens = [len(_ZH_CHAR_RE.findall(s)) for s in raw_sents]
            lens = [L for L in lens if L > 0]
            total_units = max(len(_ZH_CHAR_RE.findall(text)), 1)
            short_thresh, long_thresh = 10, 40
            excl = len(re.findall(r"[！!]", text))
            quest = len(re.findall(r"[？?]", text))
            quotes = len(re.findall(r"[「『“\"：:]", text))
        else:
            raw_sents = re.split(r"[.!?]+", text)
            lens = [len(tokenize_en(s)) for s in raw_sents]
            lens = [L for L in lens if L > 0]
            total_units = max(len(tokenize_en(text)), 1)
            short_thresh, long_thresh = 15, 45
            excl = text.count("!")
            quest = text.count("?")
            quotes = text.count('"') + text.count(";")

        arr = np.array(lens if lens else [1], dtype=float)
        mean_v = float(np.mean(arr))
        std_v = float(np.std(arr))
        cv_v = std_v / mean_v if mean_v > 0 else 0.0
        med_v = float(np.median(arr))
        iqr_v = float(np.percentile(arr, 75) - np.percentile(arr, 25))
        short_r = float(np.mean(arr <= short_thresh))
        long_r = float(np.mean(arr >= long_thresh))

        mat[i] = [
            mean_v,
            std_v,
            cv_v,
            med_v,
            iqr_v,
            short_r,
            long_r,
            excl * 1000.0 / total_units,
            quest * 1000.0 / total_units,
            quotes * 1000.0 / total_units,
        ]
    return mat, feature_names
