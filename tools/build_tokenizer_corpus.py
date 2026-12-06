#!/usr/bin/env python3
"""Builds the tokenizer qualification corpora (development tool only).

  build_tokenizer_corpus.py --out DIR [--phase0 DIR] [--belebele DIR] [--tokenizer tokenizer.json]

Writes JSONL files of {"id", "text"} records (optionally "max_tokens",
"pair") into DIR:

  real.jsonl              >= 100k real passages: docintel phase-0 corpora and
                          queries (HU/EN legal, medical, news) and every text
                          field of mteb/belebele in all 122 languages
  suite_unicode.jsonl     compatibility normalisation: fullwidth, ligatures,
                          letterlike, circled, super/subscripts, CJK compat ...
  suite_hungarian.jsonl   Hungarian accents, precomposed (NFC) and decomposed
                          (NFD / explicit U+0301 U+0308 U+030B), both cases
  suite_whitespace.jsonl  tabs, NBSP, U+2000-U+200B, U+3000, CR/LF/CRLF,
                          leading/trailing/runs, empty and whitespace-only
  suite_combining.jsonl   stacked marks, marks at start, after spaces/controls
  suite_scripts.jsonl     Latin, Cyrillic, Greek, Arabic, Hebrew, Devanagari,
                          Bengali, Thai, CJK, Hangul (incl. jamo), emoji
  suite_truncation.jsonl  texts straddling 8192 tokens and max_tokens 2/3/512/8192
                          (needs --tokenizer to place the straddling cut points)
  fuzz.jsonl              seeded random code point sequences mixing the above
  pair.jsonl              (query, passage) pairs with longest_first truncation

Everything is deterministic (fixed seeds, sorted inputs). The corpora are
data, not repository content: write them outside the repository.
"""

import argparse
import glob
import hashlib
import json
import os
import random
import sys
import unicodedata
from pathlib import Path

PHASE0 = "/Users/mark/artalis.io/data/docintel-phase0"
BELEBELE = PHASE0 + "/hf/hub/datasets--mteb--belebele/snapshots/979a211276faa22f671e69d096634193567cfd05/data"
CONTROL = ("<s>", "<pad>", "</s>", "<unk>", "<mask>")


def ok_text(s):
    try:
        s.encode("utf-8")
        return True
    except UnicodeEncodeError:  # lone surrogates cannot be UTF-8
        return False


class Writer:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.seen = set()
        self.n = 0

    def add(self, text, rid=None, dedupe=True, **extra):
        if not ok_text(text) or any(ok_text(v) is False for v in extra.values() if isinstance(v, str)):
            return
        key = (text, tuple(sorted(extra.items())))
        if dedupe:
            if key in self.seen:
                return
            self.seen.add(key)
        rec = {"id": rid if rid is not None else str(self.n), "text": text, **extra}
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.n += 1

    def close(self):
        self.f.close()
        return self.n


def cps(*ranges):
    out = []
    for r in ranges:
        if isinstance(r, int):
            out.append(r)
        else:
            out.extend(range(r[0], r[1] + 1))
    return [c for c in out if not (0xD800 <= c <= 0xDFFF)]


# ---- (a) real text -------------------------------------------------------------

def build_real(out, phase0, belebele):
    w = Writer(out)
    files = sorted(glob.glob(phase0 + "/sets/*/corpus.jsonl")) + sorted(glob.glob(phase0 + "/sets/*/queries.jsonl"))
    files += sorted(glob.glob(phase0 + "/raw/practitioner/corpora/*.jsonl"))
    for f in files:
        tag = os.path.relpath(f, phase0)
        for i, line in enumerate(open(f, encoding="utf-8")):
            r = json.loads(line)
            if isinstance(r.get("text"), str):
                w.add(r["text"], f"{tag}:{i}")
    n_domain = w.n
    for f in sorted(glob.glob(belebele + "/*.jsonl")):
        lang = Path(f).stem
        for i, line in enumerate(open(f, encoding="utf-8")):
            r = json.loads(line)
            for k in ("flores_passage", "question", "mc_answer1", "mc_answer2", "mc_answer3", "mc_answer4"):
                if isinstance(r.get(k), str):
                    w.add(r[k], f"belebele/{lang}:{i}:{k}")
    n = w.close()
    return {"records": n, "domain": n_domain, "belebele": n - n_domain, "langs": len(glob.glob(belebele + "/*.jsonl"))}


# ---- (b) targeted suites ---------------------------------------------------------

COMPAT = cps((0xFF01, 0xFF5E), (0xFF61, 0xFF9F), (0xFFE0, 0xFFEE), (0xFB00, 0xFB06), (0xFB13, 0xFB17),
             (0x2100, 0x214F), (0x2150, 0x218B), (0x2460, 0x24FF), (0x2070, 0x209F), (0x3200, 0x33FF),
             (0xF900, 0xFAD9), (0x1D400, 0x1D7FF), (0x1F100, 0x1F1AD), (0xFB50, 0xFBB1), (0xFE70, 0xFEFC),
             (0xFE10, 0xFE19), (0xFE30, 0xFE6B), (0x2F00, 0x2FD5), (0x3131, 0x318E), (0x2000, 0x206F),
             (0x00A0, 0x00FF), (0x0132, 0x0133), (0x013F, 0x0140), 0x0149, 0x017F, (0x01C4, 0x01CC),
             (0x01F1, 0x01F3), (0x02B0, 0x02FF), (0x1E00, 0x1EFF), (0x1F00, 0x1FFF), (0x2160, 0x2188),
             (0x2190, 0x21FF), (0x2200, 0x22FF), (0x2400, 0x2426), (0x3000, 0x303F), (0x30A0, 0x30FF),
             (0x1F190, 0x1F1FF), (0x1F200, 0x1F251), (0x0E00, 0x0E7F), (0x0F00, 0x0F80), (0xE000, 0xE010),
             (0xFFF0, 0xFFFD), (0x10FFFD, 0x10FFFD), 0xFEFF, 0x00AD, 0x034F, (0x180B, 0x180F), (0xFE00, 0xFE0F),
             (0x0000, 0x001F), (0x007F, 0x009F))


def build_unicode(out):
    w = Writer(out)
    for c in COMPAT:
        ch = chr(c)
        for t in (ch, f"a{ch}b", f"{ch} {ch}", f"x {ch}", f"{ch}{ch}{ch}", f"{ch}́", f"Ő{ch}ű", f"{ch}̈a"):
            w.add(t, f"U+{c:04X}")
    hand = ["™", "ﬁnance ﬂow", "① ② ⑳ ㉑ ㊿", "x² + y³ = z⁴ H₂O", "½ ¼ ¾ ⅓ ⅞", "Ⅻ ⅻ Ⅳ", "㍿ ㎏ ㎞ ㏄", "ｈｅｌｌｏ　ｗｏｒｌｄ",
            "ﾊﾝｶｸ ｶﾀｶﾅ", "№ 5 ℃ ℉ ℡ ℠", "𝐀𝐁𝐂 𝕏𝕐 𝟘𝟙", "ǅ ǈ ǋ Ĳ ŀ ŉ ſ", "Å Ω K", "ﷺ ﷻ ﻼ", "…‥ ‼ ⁇ ⁈ ⁉",
            "   ", "Ａ́ Ｅ̈", "é é", "fi ﬁ ﬀ ﬃ ﬄ ﬅ ﬆ", "µ μ ㎛", "ª º ¹ ² ³", "´ ¨ ¯ ¸ ˘ ˙ ˚ ˛ ˜ ˝",
            "ⓐⓑⓒ Ⓐ Ⓩ", "㈀ ㈎ ㉠ ㉮", "⑴ ⒈ ⒜", "ℌ ℑ ℜ ℨ ℭ", "Ǆ ǆ Ǳ ǳ", "ﹰ ﹱ ﹲ", "︵ ︶ ︷ ︸", "﹐ ﹑ ﹒"]
    for t in hand:
        w.add(t, "hand")
        w.add(unicodedata.normalize("NFD", t), "hand-nfd")
        w.add(unicodedata.normalize("NFKC", t), "hand-nfkc")
        w.add(unicodedata.normalize("NFKD", t), "hand-nfkd")
    return w.close()


HU_LETTERS = "áéíóöőúüűÁÉÍÓÖŐÚÜŰ"
HU_DECOMP = {"á": "á", "é": "é", "í": "í", "ó": "ó", "ö": "ö", "ő": "ő",
             "ú": "ú", "ü": "ü", "ű": "ű"}


def hu_words(phase0, limit=4000):
    words = {}
    for f in sorted(glob.glob(phase0 + "/sets/*-hu/corpus.jsonl")) + sorted(glob.glob(phase0 + "/sets/prac-*-hu/corpus.jsonl")):
        for line in open(f, encoding="utf-8"):
            for wd in json.loads(line)["text"].split():
                wd = wd.strip(".,;:!?()[]\"'„”«»–-")
                if any(c in HU_LETTERS for c in wd):
                    words[wd] = words.get(wd, 0) + 1
    return [w for w, _ in sorted(words.items(), key=lambda x: (-x[1], x[0]))[:limit]]


def explicit_decompose(s):
    out = []
    for c in s:
        lc = c.lower()
        if lc in HU_DECOMP:
            d = HU_DECOMP[lc]
            out.append(d[0].upper() + d[1:] if c != lc else d)
        else:
            out.append(c)
    return "".join(out)


def build_hungarian(out, phase0):
    w = Writer(out)
    for c in HU_LETTERS:
        for form in (c, unicodedata.normalize("NFD", c), explicit_decompose(c)):
            for t in (form, f"{form}{form}", f"a{form}b", f"{form} {form}", f" {form}", f"{form}́", f"{form}̈̋"):
                w.add(t, f"letter:{c}")
    rnd = random.Random(1956)
    words = hu_words(phase0)
    for i, wd in enumerate(words):
        for v in (wd, wd.upper(), wd.capitalize(), unicodedata.normalize("NFD", wd), explicit_decompose(wd),
                  unicodedata.normalize("NFD", wd.upper())):
            w.add(v, f"word:{i}")
    # Mixed precomposed/decomposed sentences.
    for i in range(3000):
        k = rnd.randint(1, 12)
        parts = []
        for wd in rnd.sample(words, k):
            r = rnd.random()
            parts.append(wd if r < 0.33 else explicit_decompose(wd) if r < 0.66 else unicodedata.normalize("NFD", wd.upper()))
        w.add(" ".join(parts), f"mix:{i}")
    for t in ["Árvíztűrő tükörfúrógép", "ÁRVÍZTŰRŐ TÜKÖRFÚRÓGÉP", "Őrült ügyvéd üldöz", "őszi szél fúj, ű és ő",
              "Öt szép szűz lány őrült írót nyúz", "Az ügyfél jogosult a végzés elleni fellebbezésre."]:
        for v in (t, unicodedata.normalize("NFD", t), explicit_decompose(t), unicodedata.normalize("NFKD", t)):
            w.add(v, "pangram")
    return w.close()


WS = [" ", "\t", "\n", "\r", "\r\n", "\v", "\f", "\u0085", " ", " ", "᠎", " ", " ",
      " ", " ", "　", "​", "‌", "‍", "⁠", "﻿", "­", "\x1c", "\x1d",
      "\x1e", "\x1f"] + [chr(c) for c in range(0x2000, 0x200b)]


def build_whitespace(out):
    w = Writer(out)
    w.add("", "empty")
    for s in WS:
        for n in (1, 2, 3, 5):
            run = s * n
            for t in (run, f"a{run}b", f"{run}a", f"a{run}", f"{run}a{run}b{run}", f"Hello,{run}world!{run}",
                      f"{run}Ő{run}"):
                w.add(t, f"U+{ord(s[0]):04X}x{n}")
    for a in WS:
        for b in WS:
            for t in (a + b, f"x{a}{b}y", f"{a} {b}", f" {a}{b} ", f"x{a}  {b}y"):
                w.add(t, "pair")
    rnd = random.Random(2000)
    for i in range(3000):
        parts = []
        for _ in range(rnd.randint(1, 10)):
            parts.append(rnd.choice(["a", "ő", "word", "Szó", "日本", "x1"]) if rnd.random() < 0.5 else
                         "".join(rnd.choice(WS) for _ in range(rnd.randint(1, 4))))
        w.add("".join(parts), f"rand:{i}")
    for n in range(1, 40):
        w.add(" " * n, f"spaces{n}")
        w.add("a" + " " * n + "b", f"inner{n}")
        w.add(" " * n + "a" + " " * n, f"lead-trail{n}")
    return w.close()


MARKS = cps((0x0300, 0x036F), (0x1AB0, 0x1ACE), (0x1DC0, 0x1DFF), (0x20D0, 0x20F0), (0xFE20, 0xFE2F),
            0x0591, 0x05B0, 0x05BC, 0x064B, 0x0650, 0x0670, 0x093C, 0x094D, 0x0951, 0x09BC, 0x09CD, 0x0E31, 0x0E47,
            0x0E4C, 0x3099, 0x309A, 0x1F3FB, 0x1F3FF, 0xFE0F, 0xFE0E, 0x200D, 0x200C, 0x034F)
BASES = ["a", "A", "o", "u", "ő", "Ő", "i", "ı", " ", "\t", "\n", "\x01", "‍", "😀", "한", "日", "ก", "क", "ب",
         "1", ".", "Ａ", "ﬁ", " ", "　", "ᄀ", "\U0001F1ED"]


def build_combining(out):
    w = Writer(out)
    for m in MARKS:
        mc = chr(m)
        for b in BASES:
            w.add(b + mc, f"U+{m:04X}")
        for t in (mc, mc * 2, mc + "a", " " + mc, "a " + mc + "b", "\n" + mc, mc * 7 + "x", "x" + mc * 9):
            w.add(t, f"U+{m:04X}")
    rnd = random.Random(301)
    for i in range(4000):
        b = rnd.choice(BASES + [""])
        stack = "".join(chr(rnd.choice(MARKS)) for _ in range(rnd.randint(1, 8)))
        pre = rnd.choice(["", " ", "x", "  ", "\t", "Ő "])
        post = rnd.choice(["", " ", "y", "  z", "́"])
        w.add(pre + b + stack + post, f"stack:{i}")
    for t in ["Z̴̡̛̖͓̣a̸̢͚̮͆l̷̰͒g̶̺̔o̴͈͌", "ặ ẫ ệ ổ ữ", "á́́", "́abc", " ́ ́ ", "̈̋",
              "ö́", "각", "각́", "क्ष", "ক্ষ",
              "é‍́"]:
        w.add(t, "hand")
    return w.close()


SCRIPT_RANGES = {
    "latin": cps((0x41, 0x5A), (0x61, 0x7A), (0xC0, 0x24F)),
    "cyrillic": cps((0x400, 0x4FF)),
    "greek": cps((0x370, 0x3FF), (0x1F00, 0x1FFE)),
    "arabic": cps((0x600, 0x6FF), (0x750, 0x77F)),
    "hebrew": cps((0x591, 0x5F4)),
    "devanagari": cps((0x900, 0x97F)),
    "bengali": cps((0x980, 0x9FE)),
    "thai": cps((0xE01, 0xE5B)),
    "cjk": cps((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x3040, 0x30FF), (0x20000, 0x2A6DF)),
    "hangul": cps((0xAC00, 0xD7A3)),
    "jamo": cps((0x1100, 0x11FF), (0x3131, 0x318E), (0xA960, 0xA97C), (0xD7B0, 0xD7FB)),
    "emoji": cps((0x1F300, 0x1F5FF), (0x1F600, 0x1F64F), (0x1F680, 0x1F6FF), (0x1F900, 0x1F9FF), (0x2600, 0x27BF)),
}
EMOJI_SEQ = ["👨‍👩‍👧‍👦", "👩🏽‍💻", "🏳️‍🌈", "🇭🇺🇬🇧🇯🇵", "🇭", "🇭🇺🇬", "👍🏻👍🏼👍🏽👍🏾👍🏿", "#️⃣ 1️⃣ *️⃣", "🏴󠁧󠁢󠁥󠁮󠁧󠁿",
             "❤️ ❤︎ ❤", "🧑‍🤝‍🧑", "👁️‍🗨️", "😀😃😄😁", "🫠🫡🫥", "©️®️™️", "🔟 ⏏️ ▶️"]
SENTENCES = ["Съешь же ещё этих мягких французских булок", "Ξεσκεπάζω την ψυχοφθόρα βδελυγμία",
             "صِف خَلقَ خَودِ كَمِثلِ الشَمسِ إِذ بَزَغَت", "דג סקרן שט בים מאוכזב ולפתע מצא חברה",
             "ऋषियों को सताने वाले दुष्ट राक्षसों के राजा रावण का सर्वनाश करने वाले", "আমি কাঁচ খেতে পারি, তাতে আমার কোনো ক্ষতি হয় না।",
             "เป็นมนุษย์สุดประเสริฐเลิศคุณค่า", "我能吞下玻璃而不伤身体。", "私はガラスを食べられます。それは私を傷つけません。",
             "나는 유리를 먹을 수 있어요. 그래도 아프지 않아요", "ᄒᆞᆫ글 ᄀᆞᄅᆞᆷ", "ㄱㄴㄷ ㅏㅑㅓ", "Tiếng Việt có dấu",
             "Iñtërnâtiônàlizætiøn", "ⲁⲛⲟⲕ ⲡⲉ", "ሰላም ልዑል", "ᏣᎳᎩ ᎦᏬᏂᎯᏍᏗ", "ꦲꦏ꧀ꦱꦫ", "ᠮᠣᠩᠭᠣᠯ"]


def build_scripts(out):
    w = Writer(out)
    rnd = random.Random(1234)
    for name, pool in SCRIPT_RANGES.items():
        for i in range(800):
            words = ["".join(chr(rnd.choice(pool)) for _ in range(rnd.randint(1, 8))) for _ in range(rnd.randint(1, 6))]
            w.add(" ".join(words), f"{name}:{i}")
        for c in pool[:: max(1, len(pool) // 400)]:
            w.add(chr(c), f"{name}:single")
    for i in range(600):
        names = rnd.sample(sorted(SCRIPT_RANGES), 3)
        w.add(" ".join("".join(chr(rnd.choice(SCRIPT_RANGES[n])) for _ in range(rnd.randint(1, 6))) for n in names),
              f"mixed:{i}")
    for t in EMOJI_SEQ + SENTENCES:
        for v in (t, f"a{t}b", f"{t} {t}", unicodedata.normalize("NFD", t), unicodedata.normalize("NFKC", t)):
            w.add(v, "hand")
    for i in range(1500):
        seq = "".join(rnd.choice(EMOJI_SEQ + ["‍", "️", "\U0001F3FB", " ", "\U0001F1ED", "\U0001F1FA"])
                      for _ in range(rnd.randint(1, 6)))
        w.add(seq, f"emoji:{i}")
    return w.close()


# ---- truncation --------------------------------------------------------------------

def build_truncation(out, phase0, tokenizer):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer)
    tok.encode_special_tokens = True
    w = Writer(out)
    maxes = (2, 3, 512, 8192)
    docs = []
    for f in sorted(glob.glob(phase0 + "/sets/aila-casedocs-en/corpus.jsonl")) + sorted(glob.glob(phase0 + "/sets/eurlexsum-hu/corpus.jsonl")):
        for line in open(f, encoding="utf-8"):
            docs.append(json.loads(line)["text"])
    long_text = "\n\n".join(docs)
    # Cut points whose content token counts straddle the 8192 limit (8190 content tokens = 8192 total).
    cuts = 0
    base = 0
    rnd = random.Random(8192)
    while cuts < 48 and base < len(long_text) - 200000:
        segment = long_text[base:base + 120000]
        lo, hi = 0, len(segment)
        target = 8186 + (cuts % 12)  # content tokens 8186..8197
        while lo < hi:
            mid = (lo + hi) // 2
            n = len(tok.encode(segment[:mid]).ids) - 2
            if n < target:
                lo = mid + 1
            else:
                hi = mid
        text = segment[:lo]
        for m in maxes:
            w.add(text, f"straddle:{cuts}", max_tokens=m)
        base += rnd.randint(20000, 60000)
        cuts += 1
    for i, d in enumerate(docs[:300]):
        for m in maxes:
            w.add(d[:rnd.randint(0, 60000)], f"doc:{i}", max_tokens=m)
    for t in ["", "a", "ab cd", "Árvíztűrő tükörfúrógép", "   ", "日本語のテキスト", "x " * 600, "ő" * 9000]:
        for m in maxes + (4, 5, 510, 511, 513, 8191):
            w.add(t, "short", max_tokens=m)
    return w.close()


# ---- pairs --------------------------------------------------------------------------

def build_pairs(out, phase0):
    w = Writer(out)
    rnd = random.Random(42)
    for s in ("belebele-hu", "eurlexsum-hu", "prac-legal-hu", "nfcorpus-en", "aila-casedocs-en-p", "prac-medical-hu"):
        qs = [json.loads(l)["text"] for l in open(f"{phase0}/sets/{s}/queries.jsonl", encoding="utf-8")]
        ps = [json.loads(l)["text"] for l in open(f"{phase0}/sets/{s}/corpus.jsonl", encoding="utf-8")]
        for i in range(400):
            q, p = rnd.choice(qs), rnd.choice(ps)
            # HF materialises every combination of overflowing windows for pairs, so
            # tiny budgets on long passages are impractical as references.
            for m in (0, 512, 8192, 64, 4):
                w.add(q, f"{s}:{i}", pair=p, max_tokens=m)
            w.add(p, f"{s}:{i}:swap", pair=q, max_tokens=rnd.choice((33, 128, 512)))
    return w.close()


# ---- (c) fuzz -------------------------------------------------------------------------

FUZZ_POOLS = {
    "ascii": cps((0x20, 0x7E)),
    "ctrl": cps((0x00, 0x1F), (0x7F, 0x9F)),
    "ws": [ord(c) for c in WS if len(c) == 1],
    "latin1": cps((0xA0, 0x24F)),
    "hu": [ord(c) for c in HU_LETTERS] + [0x301, 0x308, 0x30B],
    "marks": MARKS,
    "compat": COMPAT,
    **SCRIPT_RANGES,
    "emoji_mod": cps((0x1F3FB, 0x1F3FF), 0x200D, 0xFE0F, 0xFE0E, 0x20E3, (0x1F1E6, 0x1F1FF), (0xE0020, 0xE007F)),
    "hangul_lvt": cps((0x1100, 0x1112), (0x1161, 0x1175), (0x11A8, 0x11C2)),
    "indic": cps((0x915, 0x939), 0x94D, (0x995, 0x9B9), 0x9CD, 0x200C, 0x200D),
    "special": cps(0xFFFD, 0xFFFE, 0xFFFF, (0xFDD0, 0xFDEF), (0xE000, 0xE0FF), (0xF0000, 0xF00FF), 0x10FFFF, 0xE0001,
                   0x2581, 0x2580, 0x2582),
    "any_bmp": [c for c in range(0x80, 0x10000) if not 0xD800 <= c <= 0xDFFF],
    "any": None,
}


def rand_any(rnd):
    while True:
        c = rnd.randrange(0x110000)
        if not 0xD800 <= c <= 0xDFFF:
            return c


def build_fuzz(out, n, seed):
    w = Writer(out)
    rnd = random.Random(seed)
    names = sorted(FUZZ_POOLS)
    i = 0
    while w.n < n:
        k = rnd.randint(1, 4)
        mix = rnd.sample(names, k)
        length = rnd.choice((1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128))
        s = []
        for _ in range(length):
            p = FUZZ_POOLS[rnd.choice(mix)]
            s.append(chr(rand_any(rnd) if p is None else rnd.choice(p)))
        text = "".join(s)
        i += 1
        if any(c in text for c in CONTROL):
            continue  # literal control strings are qualified separately
        w.add(text, f"fuzz:{i}:{'+'.join(mix)}")
    return w.close()


def build_literal(out):
    """Inputs containing the five control strings (the literal-text deviation)."""
    w = Writer(out)
    base = ["<s>", "<pad>", "</s>", "<unk>", "<mask>", "<s></s>", "a<s>b", " <mask> ", "<mask>", "Hello <mask>!",
            "x</s></s>y", "＜s＞", "＜mask＞ fullwidth", "<S> <Mask>", "<<s>>", "<s >", "</ s>", " <unk>　",
            "<pad><pad><pad>", "Ő<s>ű", "日本<mask>語", "<s>" * 50]
    for t in base:
        w.add(t, "hand")
        w.add(t + " tail", "hand")
        w.add("head " + t, "hand")
    rnd = random.Random(5)
    words = ["a", "ő", "word", "日本", "😀", "<s>", "</s>", "<pad>", "<unk>", "<mask>", " ", "  ", "\t", "＜s＞"]
    for i in range(3000):
        w.add("".join(rnd.choice(words) for _ in range(rnd.randint(1, 12))), f"rand:{i}")
    return w.close()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--phase0", default=PHASE0)
    ap.add_argument("--belebele", default=BELEBELE)
    ap.add_argument("--tokenizer", help="tokenizer.json used only to place the 8192-straddling cuts")
    ap.add_argument("--fuzz", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=20261206)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    stats = {}
    stats["real"] = build_real(a.out / "real.jsonl", a.phase0, a.belebele)
    stats["suite_unicode"] = build_unicode(a.out / "suite_unicode.jsonl")
    stats["suite_hungarian"] = build_hungarian(a.out / "suite_hungarian.jsonl", a.phase0)
    stats["suite_whitespace"] = build_whitespace(a.out / "suite_whitespace.jsonl")
    stats["suite_combining"] = build_combining(a.out / "suite_combining.jsonl")
    stats["suite_scripts"] = build_scripts(a.out / "suite_scripts.jsonl")
    if a.tokenizer:
        stats["suite_truncation"] = build_truncation(a.out / "suite_truncation.jsonl", a.phase0, a.tokenizer)
    stats["pair"] = build_pairs(a.out / "pair.jsonl", a.phase0)
    stats["fuzz"] = build_fuzz(a.out / "fuzz.jsonl", a.fuzz, a.seed)
    stats["literal"] = build_literal(a.out / "literal.jsonl")
    files = {p.name: sha256(p) for p in sorted(a.out.glob("*.jsonl"))}
    manifest = {"generator": "tools/build_tokenizer_corpus.py", "generator_sha256": sha256(__file__),
                "seed": a.seed, "stats": stats, "files": files}
    (a.out / "corpus-manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    json.dump(stats, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
