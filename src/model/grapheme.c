/*
 * Extended grapheme cluster segmentation, a C transcription of
 * GraphemeCursor::next_boundary from the Rust crate unicode-segmentation
 * 1.13.3 (Unicode 17.0.0) as used by `str::graphemes(true)`, which is what
 * Hugging Face tokenizers 0.23.3 runs in its Precompiled normalizer. Where the
 * crate and UAX #29 could differ, the crate's logic is followed:
 *   - check_pair() reproduces the crate's rule ordering (GB3..GB13, GB999);
 *   - GB9c scans back over InCB=Linker / InCB=Extend code points
 *     (handle_incb_consonant), GB11 over GCB=Extend (handle_emoji), and
 *     GB12/13 count Regional Indicators (handle_regional);
 *   - categories come from the crate's own tables (grapheme_tables.h) and
 *     its ASCII fast path.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#include "internal.h"

#include "grapheme_tables.h"

/* Decodes one scalar value at text[*i] (valid UTF-8 guaranteed by callers)
 * and advances *i past it. */
static uint32_t decode_next(const uint8_t *text, size_t *i) {
    uint32_t b = text[*i];
    if (b < 0x80) {
        *i += 1;
        return b;
    }
    if (b < 0xE0) {
        uint32_t c = ((b & 0x1Fu) << 6) | (text[*i + 1] & 0x3Fu);
        *i += 2;
        return c;
    }
    if (b < 0xF0) {
        uint32_t c = ((b & 0x0Fu) << 12) | ((text[*i + 1] & 0x3Fu) << 6) | (text[*i + 2] & 0x3Fu);
        *i += 3;
        return c;
    }
    uint32_t c = ((b & 0x07u) << 18) | ((text[*i + 1] & 0x3Fu) << 12) |
                 ((text[*i + 2] & 0x3Fu) << 6) | (text[*i + 3] & 0x3Fu);
    *i += 4;
    return c;
}

/* Decodes the scalar value ending at text[*i - 1] and moves *i to its start. */
static uint32_t decode_prev(const uint8_t *text, size_t *i) {
    size_t start = *i - 1;
    while ((text[start] & 0xC0u) == 0x80u)
        start--;
    *i = start;
    size_t j = start;
    return decode_next(text, &j);
}

static size_t range_find(const axl_grapheme_range *r, size_t n, uint32_t c) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (c < r[mid].lo)
            hi = mid;
        else if (c > r[mid].hi)
            lo = mid + 1;
        else
            return mid;
    }
    return n;
}

/* GraphemeCursor::grapheme_category, including its ASCII fast path. */
static int category(uint32_t c) {
    if (c <= 0x7E) {
        if (c >= 0x20)
            return AXL_GC_Any;
        return c == '\n' ? AXL_GC_LF : c == '\r' ? AXL_GC_CR : AXL_GC_Control;
    }
    size_t n = sizeof axl_gcb_ranges / sizeof axl_gcb_ranges[0];
    size_t k = range_find(axl_gcb_ranges, n, c);
    return k == n ? AXL_GC_Any : axl_gcb_cats[k];
}

static bool is_incb_extend(uint32_t c) {
    size_t n = sizeof axl_incb_extend_ranges / sizeof axl_incb_extend_ranges[0];
    return range_find(axl_incb_extend_ranges, n, c) != n;
}

static bool is_incb_linker(uint32_t c) {
    size_t lo = 0, hi = sizeof axl_incb_linkers / sizeof axl_incb_linkers[0];
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (axl_incb_linkers[mid] == c)
            return true;
        if (axl_incb_linkers[mid] < c)
            lo = mid + 1;
        else
            hi = mid;
    }
    return false;
}

enum { PAIR_NOT_BREAK, PAIR_BREAK, PAIR_EXTENDED, PAIR_INCB, PAIR_REGIONAL, PAIR_EMOJI };

/* check_pair() from grapheme.rs, same arm order. */
static int check_pair(int before, int after) {
    if (before == AXL_GC_CR && after == AXL_GC_LF)
        return PAIR_NOT_BREAK; /* GB3 */
    if (before == AXL_GC_Control || before == AXL_GC_CR || before == AXL_GC_LF)
        return PAIR_BREAK; /* GB4 */
    if (after == AXL_GC_Control || after == AXL_GC_CR || after == AXL_GC_LF)
        return PAIR_BREAK; /* GB5 */
    if (before == AXL_GC_L &&
        (after == AXL_GC_L || after == AXL_GC_V || after == AXL_GC_LV || after == AXL_GC_LVT))
        return PAIR_NOT_BREAK; /* GB6 */
    if ((before == AXL_GC_LV || before == AXL_GC_V) && (after == AXL_GC_V || after == AXL_GC_T))
        return PAIR_NOT_BREAK; /* GB7 */
    if ((before == AXL_GC_LVT || before == AXL_GC_T) && after == AXL_GC_T)
        return PAIR_NOT_BREAK; /* GB8 */
    if (after == AXL_GC_Extend || after == AXL_GC_ZWJ)
        return PAIR_NOT_BREAK; /* GB9 */
    if (after == AXL_GC_SpacingMark)
        return PAIR_EXTENDED; /* GB9a */
    if (before == AXL_GC_Prepend)
        return PAIR_EXTENDED; /* GB9b */
    if (after == AXL_GC_InCB_Consonant)
        return PAIR_INCB; /* GB9c */
    if (before == AXL_GC_ZWJ && after == AXL_GC_Extended_Pictographic)
        return PAIR_EMOJI; /* GB11 */
    if (before == AXL_GC_Regional_Indicator && after == AXL_GC_Regional_Indicator)
        return PAIR_REGIONAL; /* GB12, GB13 */
    return PAIR_BREAK;        /* GB999 */
}

/* handle_incb_consonant over text[0, end): break unless the code points
 * before `end`, skipping InCB=Extend and counting InCB=Linker, end at an
 * InCB=Consonant with at least one linker in between. The crate combines its
 * forward linker count with this backward count; both cover exactly the same
 * window (since the last code point that is neither linker nor InCB=Extend),
 * so the scan alone decides the same way. */
static bool incb_break(const uint8_t *text, size_t end) {
    size_t i = end, linkers = 0;
    while (i > 0) {
        uint32_t c = decode_prev(text, &i);
        if (is_incb_linker(c))
            linkers++;
        else if (!is_incb_extend(c))
            return !(linkers > 0 && category(c) == AXL_GC_InCB_Consonant);
    }
    return true; /* start of text */
}

/* handle_emoji over text[0, end), seen_zwj = false: the code point before
 * `end` must be ZWJ, then GCB=Extend* back to an Extended_Pictographic. */
static bool emoji_break(const uint8_t *text, size_t end) {
    size_t i = end;
    if (i == 0)
        return true;
    if (category(decode_prev(text, &i)) != AXL_GC_ZWJ)
        return true;
    while (i > 0) {
        int cat = category(decode_prev(text, &i));
        if (cat == AXL_GC_Extended_Pictographic)
            return false;
        if (cat != AXL_GC_Extend)
            return true;
    }
    return true;
}

/*
 * Precondition: `pos` is 0 or a boundary returned by an earlier call (i.e. a
 * boundary of the segmentation that starts at offset 0), and pos < length.
 *
 * Lookbehind state and why `pos` being a boundary suffices:
 *   - Regional Indicators: the crate decides RI|RI by the parity of the RI run
 *     before the candidate. The count here starts at 0 at `pos`. If text[pos]
 *     is not RI the count is reset on the first step anyway; if it is RI and
 *     preceded by RI, pos being a boundary means the run before pos has even
 *     length, so the parity is unchanged.
 *   - GB9c and GB11 scan backwards from the candidate exactly as the crate
 *     does (incb_break, emoji_break). Those scans may pass `pos` only through
 *     GCB=Extend/ZWJ code points, which can follow a boundary only after a
 *     control or at the start of text, both of which end the scan with the
 *     same answer the crate gives.
 */
size_t axl_grapheme_next(const uint8_t *text, size_t length, size_t pos) {
    size_t offset = pos;
    uint32_t ch = decode_next(text, &offset);
    int before = category(ch);
    size_t ris = before == AXL_GC_Regional_Indicator ? 1 : 0;
    while (offset < length) {
        size_t next = offset;
        ch = decode_next(text, &next);
        int after = category(ch);
        bool is_break;
        switch (check_pair(before, after)) {
        case PAIR_NOT_BREAK:
            is_break = false;
            break;
        case PAIR_EXTENDED: /* is_extended = true */
            is_break = false;
            break;
        case PAIR_INCB:
            is_break = incb_break(text, offset);
            break;
        case PAIR_REGIONAL:
            is_break = ris % 2 == 0;
            break;
        case PAIR_EMOJI:
            is_break = emoji_break(text, offset);
            break;
        default:
            is_break = true;
            break;
        }
        if (is_break)
            return offset;
        offset = next;
        before = after;
        ris = after == AXL_GC_Regional_Indicator ? ris + 1 : 0;
    }
    return length;
}
