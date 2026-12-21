"""Public-domain corpus loaders and parsers for stylo-bench.

Supports:
  1. The Federalist Papers (Project Gutenberg #1404, 85 essays) with canonical
     Mosteller & Wallace (1964) / modern consensus ground-truth authorship map.
  2. Dream of the Red Chamber / 紅樓夢 (Project Gutenberg #24264, 120 chapters)
     with OCR/header-deduplication fixes and Traditional->Simplified normalization.
  3. Simplified Chinese 120-chapter edition (`hlm_simplified.txt`) for clean
     chapter titles and independent cross-edition robustness validation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import requests

USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)

PG_FEDERALIST_URL = "https://www.gutenberg.org/cache/epub/1404/pg1404.txt"
PG_HONGLOUMENG_URL = "https://www.gutenberg.org/cache/epub/24264/pg24264.txt"
SIMP_HONGLOUMENG_URL = (
    "https://raw.githubusercontent.com/hankinghu/literature-books/master/"
    "%E7%BA%A2%E6%A5%BC%E6%A2%A6.txt"
)

FEDERALIST_HAMILTON = [
    1, 6, 7, 8, 9, 11, 12, 13, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    30, 31, 32, 33, 34, 35, 36, 59, 60, 61, 65, 66, 67, 68, 69, 70, 71, 72, 73,
    74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85,
]
FEDERALIST_MADISON = [10, 14, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48]
FEDERALIST_JAY = [2, 3, 4, 5, 64]
FEDERALIST_JOINT = [18, 19, 20]
FEDERALIST_DISPUTED = [49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 62, 63]


def federalist_ground_truth() -> Dict[int, Dict[str, str]]:
    """Return canonical ground-truth metadata for all 85 Federalist Papers."""
    gt: Dict[int, Dict[str, str]] = {}
    for n in FEDERALIST_HAMILTON:
        gt[n] = {"split": "undisputed", "author": "Hamilton", "consensus": "Hamilton"}
    for n in FEDERALIST_MADISON:
        gt[n] = {"split": "undisputed", "author": "Madison", "consensus": "Madison"}
    for n in FEDERALIST_JAY:
        gt[n] = {"split": "undisputed", "author": "Jay", "consensus": "Jay"}
    for n in FEDERALIST_JOINT:
        gt[n] = {"split": "joint", "author": "Joint", "consensus": "Madison"}
    for n in FEDERALIST_DISPUTED:
        gt[n] = {"split": "disputed", "author": "Disputed", "consensus": "Madison"}
    assert len(gt) == 85 and set(gt.keys()) == set(range(1, 86))
    return gt


TRAD_TO_SIMP = str.maketrans({
    "這": "这", "說": "说", "罷": "罢", "嗎": "吗", "來": "来", "個": "个",
    "為": "为", "與": "与", "將": "将", "還": "还", "沒": "没", "無": "无",
    "裏": "里", "裡": "里", "麼": "么", "樣": "样", "過": "过", "著": "着",
    "雖": "虽", "卻": "却", "並": "并", "從": "从", "給": "给", "對": "对",
    "點": "点", "兩": "两", "們": "们", "處": "处", "見": "见", "聽": "听",
    "問": "问", "於": "于", "則": "则", "頗": "颇", "豈": "岂", "極": "极",
    "剛": "刚", "須": "须", "應": "应", "當": "当", "該": "该", "會": "会",
    "願": "愿", "別": "别", "誰": "谁", "幾": "几", "連": "连", "喲": "哟",
    "兒": "儿", "頭": "头", "實": "实", "時": "时", "氣": "气", "話": "话",
    "語": "语", "請": "请", "讓": "让", "進": "进", "發": "发", "經": "经",
    "開": "开", "關": "关", "門": "门", "間": "间", "聞": "闻", "難": "难",
    "離": "离", "雙": "双", "雜": "杂", "寶": "宝", "賈": "贾", "鳳": "凤",
    "襲": "袭", "釵": "钗", "榮": "荣", "寧": "宁", "國": "国", "親": "亲",
    "邊": "边", "總": "总", "覺": "觉", "歡": "欢", "勸": "劝", "買": "买",
    "賣": "卖", "錯": "错", "錢": "钱", "銀": "银", "長": "长", "張": "张",
    "後": "后", "復": "复", "複": "复", "雲": "云", "風": "风", "飛": "飞",
    "馬": "马", "鳥": "鸟", "魚": "鱼", "龍": "龙", "龜": "龟", "齊": "齐",
    "齒": "齿", "黨": "党", "驚": "惊", "觸": "触", "懺": "忏", "優": "优",
    "懷": "怀", "體": "体", "機": "机", "異": "异", "餘": "余", "盡": "尽",
    "斷": "断", "書": "书", "畫": "画", "萬": "万", "舉": "举", "興": "兴",
    "舊": "旧", "藝": "艺", "藥": "药", "蘭": "兰", "號": "号", "蟲": "虫",
    "補": "补", "裝": "装", "計": "计", "討": "讨", "記": "记", "許": "许",
    "設": "设", "訴": "诉", "診": "诊", "詞": "词", "試": "试", "詩": "诗",
    "誠": "诚", "詳": "详", "認": "认", "論": "论", "證": "证", "評": "评",
    "識": "识", "護": "护", "讀": "读", "變": "变", "讚": "赞", "貞": "贞",
    "財": "财", "責": "责", "賢": "贤", "貧": "贫", "貨": "货", "貴": "贵",
    "費": "费", "貼": "贴", "賀": "贺", "資": "资", "賞": "赏", "賜": "赐",
    "賠": "赔", "賴": "赖", "賺": "赚", "賽": "赛", "贈": "赠", "趕": "赶",
    "趙": "赵", "趨": "趋", "跡": "迹", "踐": "践", "踴": "踊", "蹤": "踪",
    "車": "车", "輕": "轻", "載": "载", "輩": "辈", "輪": "轮", "輸": "输",
    "辭": "辞", "辦": "办", "達": "达", "違": "违", "遠": "远", "適": "适",
    "選": "选", "遺": "遗", "邁": "迈", "鄧": "邓", "鄭": "郑", "鄰": "邻",
    "醫": "医", "釋": "释", "鍾": "钟", "針": "针", "釣": "钓", "鎖": "锁",
    "鎮": "镇", "鏡": "镜", "鐵": "铁", "鑒": "鉴", "閉": "闭", "閑": "闲",
    "閒": "闲", "悶": "闷", "鬧": "闹", "閱": "阅", "闊": "阔", "隊": "队",
    "陽": "阳", "陰": "阴", "陣": "阵", "階": "阶", "際": "际", "陸": "陆",
    "陳": "陈", "險": "险", "隨": "随", "隱": "隐", "靜": "静", "響": "响",
    "頁": "页", "頂": "顶", "項": "项", "順": "顺", "預": "预", "頓": "顿",
    "領": "领", "題": "题", "顏": "颜", "類": "类", "顧": "顾", "顯": "显",
    "飲": "饮", "飯": "饭", "飾": "饰", "飽": "饱", "養": "养", "館": "馆",
    "駕": "驾", "罵": "骂", "驗": "验", "髮": "发", "鬱": "郁", "鮮": "鲜",
    "鳴": "鸣", "鴉": "鸦", "鴛": "鸳", "鴦": "鸯", "鵝": "鹅", "鶴": "鹤",
    "鷹": "鹰", "麗": "丽", "麥": "麦", "麵": "面", "齋": "斋",
})


@dataclass
class Document:
    doc_id: int
    title: str
    text: str
    author: str
    split: str
    consensus: str


def download_file(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 10_000 and not force:
        return dest
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def load_federalist(raw_path: Path) -> List[Document]:
    """Parse Project Gutenberg #1404 into exactly 85 clean Federalist essays."""
    raw = raw_path.read_text(encoding="utf-8-sig")
    start_m = re.search(r"\*\*\* START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", raw)
    end_m = re.search(r"\*\*\* END OF THE PROJECT GUTENBERG EBOOK.*", raw)
    body = raw[start_m.end(): end_m.start() if end_m else len(raw)]

    pattern = re.compile(r"(?m)^FEDERALIST No\. (\d+)\s*$")
    matches = list(pattern.finditer(body))
    gt = federalist_ground_truth()

    docs: Dict[int, Document] = {}
    for idx, m in enumerate(matches):
        num = int(m.group(1))
        if num in docs:
            continue
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        chunk = body[start:end].strip()
        lines = [ln.strip() for ln in chunk.splitlines()]
        non_empty = [ln for ln in lines if ln]
        title = non_empty[0] if non_empty else f"Federalist No. {num}"

        sal_idx = None
        for i, ln in enumerate(lines[:25]):
            if re.match(r"^To the People of the State of New York[:.]?\s*$", ln, re.I):
                sal_idx = i
                break
        text_lines = lines[sal_idx + 1:] if sal_idx is not None else lines[3:]
        text = "\n".join(text_lines).strip()
        text = re.sub(r"\n+\s*PUBLIUS\.?\s*$", "", text, flags=re.I).strip()

        meta = gt[num]
        docs[num] = Document(
            doc_id=num,
            title=f"第 {num} 篇：{title}",
            text=text,
            author=meta["author"],
            split=meta["split"],
            consensus=meta["consensus"],
        )

    ordered = [docs[i] for i in range(1, 86)]
    assert len(ordered) == 85, f"Expected 85 Federalist essays, got {len(ordered)}"
    return ordered


def _parse_chinese_chapter_num(num_str: str) -> int:
    digits = {"零": 0, "〇": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    if all(ch in digits for ch in num_str) and len(num_str) == 3:
        return digits[num_str[0]] * 100 + digits[num_str[1]] * 10 + digits[num_str[2]]
    total = 0
    current = 0
    for ch in num_str:
        if ch in digits:
            current = digits[ch]
        elif ch == "十":
            total += (current if current > 0 else 1) * 10
            current = 0
        elif ch == "百":
            total += (current if current > 0 else 1) * 100
            current = 0
    return total + current


def normalize_chinese(text: str) -> str:
    return text.translate(TRAD_TO_SIMP)


def load_hongloumeng_simplified(raw_path: Path) -> List[Document]:
    """Parse clean Simplified Chinese 120-chapter edition (`第N章 ...`)."""
    raw = raw_path.read_text(encoding="utf-8-sig")
    pattern = re.compile(r"(?m)^第(\d+)章\s+([^\n]+)$")
    matches = list(pattern.finditer(raw))
    docs: List[Document] = []
    for idx, m in enumerate(matches):
        num = int(m.group(1))
        title_rest = m.group(2).strip()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
        chapter_body = raw[start:end].strip()
        docs.append(Document(
            doc_id=num,
            title=f"第{num}回 {title_rest}",
            text=chapter_body,
            author="前80回（曹雪芹）" if num <= 80 else "后40回（续作）",
            split="part1" if num <= 80 else "part2",
            consensus="Cao" if num <= 80 else "Post80",
        ))
    docs.sort(key=lambda d: d.doc_id)
    assert len(docs) == 120 and [d.doc_id for d in docs] == list(range(1, 121)), (
        f"Expected 120 simplified HLM chapters, got {len(docs)}"
    )
    return docs


def load_hongloumeng(
    raw_path: Path,
    normalize_script: bool = True,
    clean_titles: Dict[int, str] | None = None,
) -> List[Document]:
    """Parse Project Gutenberg #24264 into exactly 120 clean chapters."""
    raw = raw_path.read_text(encoding="utf-8-sig")
    start_m = re.search(r"\*\*\* START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", raw)
    end_m = re.search(r"\*\*\* END OF THE PROJECT GUTENBERG EBOOK.*", raw)
    body = raw[start_m.end(): end_m.start() if end_m else len(raw)]

    header_re = re.compile(r"(?m)^第([一二三四五六七八九十百零〇]+)回(?:[\s\u3000]+([^\n]*)|$)")
    raw_matches = list(header_re.finditer(body))

    cleaned_matches = []
    seen_nums = set()
    for m in raw_matches:
        num = _parse_chinese_chapter_num(m.group(1))
        if not (1 <= num <= 120):
            continue
        if num in seen_nums:
            if cleaned_matches and cleaned_matches[-1][0] == num and (m.start() - cleaned_matches[-1][1].end()) < 120:
                cleaned_matches[-1] = (num, m)
            continue
        seen_nums.add(num)
        cleaned_matches.append((num, m))

    docs: List[Document] = []
    for idx, (num, m) in enumerate(cleaned_matches):
        title_rest = (m.group(2) or "").strip()
        start = m.end()
        end = cleaned_matches[idx + 1][1].start() if idx + 1 < len(cleaned_matches) else len(body)
        chapter_body = body[start:end].strip()

        inline_split = re.search(r"[\s\u3000]+(話說|卻說|话说|却说)", title_rest)
        if inline_split:
            leaked_body = title_rest[inline_split.start():].strip()
            title_rest = title_rest[:inline_split.start()].strip()
            chapter_body = leaked_body + "\n" + chapter_body

        if not title_rest:
            lines = [ln.strip() for ln in chapter_body.splitlines() if ln.strip() and not re.match(r"^[-=—_\s]+$", ln.strip())]
            if lines and len(lines[0]) <= 36 and "。" not in lines[0] and "．" not in lines[0]:
                title_rest = lines[0]
                chapter_body = "\n".join(lines[1:]).strip()

        title_rest = re.sub(r"[\s\u3000]+[話卻话却]$", "", title_rest).strip()
        if re.match(r"^[-=—_\s]+$", title_rest):
            title_rest = ""
        title_rest = re.sub(r"[@\ufffd]", " ", title_rest).strip()
        chapter_body = chapter_body.replace("\ufffd", "")

        if normalize_script:
            title_rest = normalize_chinese(title_rest)
            chapter_body = normalize_chinese(chapter_body)

        final_title = clean_titles[num] if (clean_titles and num in clean_titles) else f"第{num}回 {title_rest}".strip()

        docs.append(Document(
            doc_id=num,
            title=final_title,
            text=chapter_body,
            author="前80回（曹雪芹）" if num <= 80 else "后40回（续作）",
            split="part1" if num <= 80 else "part2",
            consensus="Cao" if num <= 80 else "Post80",
        ))

    docs.sort(key=lambda d: d.doc_id)
    assert len(docs) == 120 and [d.doc_id for d in docs] == list(range(1, 121)), (
        f"Expected 120 HLM chapters, got {len(docs)}"
    )
    return docs


def load_hongloumeng_chengyi(raw_path: Path, clean_titles: Dict[int, str] | None = None) -> List[Document]:
    """Parse pure Cheng-Yi (纯程乙本, 1792) 120-chapter Simplified text."""
    raw = raw_path.read_text(encoding="utf-8-sig", errors="replace")
    header_re = re.compile(r"(?m)^第([一二三四五六七八九十百零〇]+)回(?:[\s\u3000]*([^\n]*))$")
    raw_matches = list(header_re.finditer(raw))
    cleaned = []
    seen = set()
    for m in raw_matches:
        num = _parse_chinese_chapter_num(m.group(1))
        rest = (m.group(2) or "").strip()
        if not (1 <= num <= 120) or rest.startswith(("中既", "也", "了")):
            continue
        if num in seen:
            continue
        seen.add(num)
        cleaned.append((num, m))

    docs: List[Document] = []
    for idx, (num, m) in enumerate(cleaned):
        start = m.end()
        end = cleaned[idx + 1][1].start() if idx + 1 < len(cleaned) else len(raw)
        body = raw[start:end].strip()
        title_rest = (m.group(2) or "").strip()
        final_title = clean_titles[num] if (clean_titles and num in clean_titles) else f"第{num}回 {title_rest}".strip()
        docs.append(Document(
            doc_id=num,
            title=final_title,
            text=body,
            author="前80回（曹雪芹）" if num <= 80 else "后40回（续作）",
            split="part1" if num <= 80 else "part2",
            consensus="Cao" if num <= 80 else "Post80",
        ))
    docs.sort(key=lambda d: d.doc_id)
    assert len(docs) == 120 and [d.doc_id for d in docs] == list(range(1, 121)), (
        f"Expected 120 Cheng-Yi chapters, got {len(docs)}"
    )
    return docs
