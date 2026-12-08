/-
Bounds checks of the strict JSON parser (src/core/json.c): the closing-quote
scan, UTF-8 validation and encoding (src/core/bounds.c), and the allocation
size guard axl_mul_overflow (src/core/foundation.c).

* Tables (`decide`): JsonData.lean is exported from the C functions by
  formal/json/driver.c. The UTF-8 rows summarise exhaustive scans run by the
  driver over every input of 1 to 4 bytes and every code point; the driver
  counts disagreements, and Lean checks the counts are zero and that the
  summary equals Unicode's Table 3-7.
* General theorems: the scan never passes the end of its input; a decoded
  string never outgrows the buffer parse_string_raw allocates; the number
  buffer of parse_number holds the longest accepted number. The decoder's
  per-escape byte counts and the number grammar are a hand model of json.c,
  pinned by source-map.json.
-/
import JsonData
set_option maxRecDepth 100000
set_option maxHeartbeats 4000000
namespace AxlJson

def b2n (b : Bool) : Nat := if b then 1 else 0
def maxU : Nat := 18446744073709551615  -- SIZE_MAX on the 64-bit targets (sizeBits)

/-! Closing-quote scan (axl_json_string_end). Bytes: 34 '"', 92 '\\'. -/

/-- Offset of the first unescaped quote of s, or its length. A backslash
skips the next byte; a final backslash ends the input. -/
def strEnd : List Nat → Nat
  | [] => 0
  | [c] => if c = 34 then 0 else 1
  | c :: x :: rest => if c = 34 then 0 else if c = 92 then strEnd rest + 2 else strEnd (x :: rest) + 1

def alpha (d : Nat) : Nat := if d = 0 then 34 else if d = 1 then 92 else 97
def pad6 (s : List Nat) : List Nat := s ++ List.replicate (6 - s.length) 0
def strDomain : List (List Nat) :=
  (List.range 7).flatMap fun len => (List.range (3 ^ len)).map fun code =>
    len :: pad6 ((List.range len).map fun k => alpha (code / 3 ^ k % 3))

theorem stringEndCoverage : stringEndRows.map (List.take 7) = strDomain := by decide
theorem stringEndTable : stringEndRows.all (fun r => r.length == 8 &&
    r[7]! == strEnd ((r.drop 1).take r[0]!)) = true := by decide

/-- The scan stays within the input: it never returns more than its end. -/
theorem strEnd_le : ∀ (n : Nat) (s : List Nat), s.length ≤ n → strEnd s ≤ s.length := by
  intro n
  induction n with
  | zero => intro s h; cases s with
    | nil => simp [strEnd]
    | cons _ _ => simp at h
  | succ n ih =>
    intro s h
    match s with
    | [] => simp [strEnd]
    | [c] => simp only [strEnd, List.length_singleton]; split <;> omega
    | c :: x :: rest =>
      simp only [List.length_cons] at h
      have h1 := ih rest (by omega)
      have h2 := ih (x :: rest) (by simp only [List.length_cons]; omega)
      simp only [strEnd, List.length_cons] at h2 ⊢
      split
      · omega
      · split <;> omega

/-- When the scan stops inside the input, it stops at a quote. -/
theorem strEnd_quote : ∀ (n : Nat) (s : List Nat), s.length ≤ n →
    strEnd s < s.length → s[strEnd s]? = some 34 := by
  intro n
  induction n with
  | zero => intro s h; cases s with
    | nil => simp [strEnd]
    | cons _ _ => simp at h
  | succ n ih =>
    intro s h hlt
    match s with
    | [] => simp [strEnd] at hlt
    | [c] =>
      by_cases hc : c = 34
      · simp [strEnd, hc]
      · simp [strEnd, hc] at hlt
    | c :: x :: rest =>
      simp only [List.length_cons] at h hlt
      by_cases hc : c = 34
      · simp [strEnd, hc]
      · by_cases hb : c = 92
        · simp only [strEnd] at hlt ⊢
          rw [if_neg hc, if_pos hb] at hlt ⊢
          have := ih rest (by omega) (by omega)
          simpa using this
        · simp only [strEnd] at hlt ⊢
          rw [if_neg hc, if_neg hb] at hlt ⊢
          have := ih (x :: rest) (by simp only [List.length_cons]; omega)
            (by simp only [List.length_cons]; omega)
          simpa using this

/-! UTF-8 validation (axl_utf8_valid): Unicode 17.0 Table 3-7, well-formed
byte sequences. Row: lead byte, length (0 ill-formed, 1 ASCII), accepted
range of the second byte. -/

def leadSpec (b : Nat) : List Nat :=
  if b < 0x80 then [1, 0, 0]
  else if 0xC2 ≤ b ∧ b ≤ 0xDF then [2, 0x80, 0xBF]
  else if b = 0xE0 then [3, 0xA0, 0xBF]
  else if 0xE1 ≤ b ∧ b ≤ 0xEC then [3, 0x80, 0xBF]
  else if b = 0xED then [3, 0x80, 0x9F]
  else if 0xEE ≤ b ∧ b ≤ 0xEF then [3, 0x80, 0xBF]
  else if b = 0xF0 then [4, 0x90, 0xBF]
  else if 0xF1 ≤ b ∧ b ≤ 0xF3 then [4, 0x80, 0xBF]
  else if b = 0xF4 then [4, 0x80, 0x8F]
  else [0, 0, 0]

/-- The C validator's lead-byte rows are exactly Table 3-7. -/
theorem utf8LeadTable : utf8LeadRows = (List.range 256).map fun b => b :: leadSpec b := by decide

/-- The driver's exhaustive scans found no input of 1..4 bytes where the C
validator differs from those rows (bytes after the second must be
continuation bytes), and it never returns more than the bytes available. -/
theorem utf8ScanTable : utf8ScanRows.map (List.take 2) = [[1, 0], [2, 0], [3, 0], [4, 0]] ∧
    utf8ScanRows.all (fun r => r[2]! ≤ r[0]!) = true := by decide

/-! UTF-8 encoding (axl_utf8_put). -/

def putLen (cp : Nat) : Nat :=
  if cp < 0x80 then 1 else if cp < 0x800 then 2 else if cp < 0x10000 then 3 else 4

/-- Every code point 0..0x10FFFF: the runs of equal length cover the range
contiguously, the length is putLen, and the encoding validates back to that
length, except for the surrogates, which the parser never encodes. -/
theorem utf8PutTable : utf8PutRows = [[0, 0x80, 1, 1], [0x80, 0x800, 2, 1], [0x800, 0xD800, 3, 1],
    [0xD800, 0xE000, 3, 0], [0xE000, 0x10000, 3, 1], [0x10000, 0x110000, 4, 1]] := by decide

theorem putLen_bmp (cp : Nat) (h : cp < 0x10000) : putLen cp ≤ 3 := by
  unfold putLen; split <;> (try split) <;> (try split) <;> omega

/-! The decoder of parse_string_raw (hand model of json.c). It allocates the
body length q - s plus one byte, then decodes the body [s, q) piece by piece:
a well-formed UTF-8 sequence of k bytes (1..4, from axl_utf8_valid), a simple
escape (2 bytes in, 1 out), a \uXXXX escape of a non-surrogate BMP code point
(6 in, putLen out) or a surrogate pair (12 in, 4 out). -/

inductive Piece | raw (k : Nat) | esc | bmp (cp : Nat) | pair

def consumed : Piece → Nat | .raw k => k | .esc => 2 | .bmp _ => 6 | .pair => 12
def produced : Piece → Nat | .raw k => k | .esc => 1 | .bmp cp => putLen cp | .pair => 4
def wellFormed : Piece → Prop | .raw k => 1 ≤ k ∧ k ≤ 4 | .bmp cp => cp < 0x10000 | _ => True

/-- The decoded length never exceeds the body length, so the bytes and the
terminating NUL (written at the decoded length) fit the allocation. -/
theorem decode_fits (ps : List Piece) (h : ∀ p ∈ ps, wellFormed p) :
    (ps.map produced).sum < (ps.map consumed).sum + 1 := by
  suffices (ps.map produced).sum ≤ (ps.map consumed).sum by omega
  induction ps with
  | nil => simp
  | cons p ps ih =>
    simp only [List.map_cons, List.sum_cons]
    have hp := h p (List.mem_cons_self ..)
    have := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
    cases p with
    | raw k => simp only [produced, consumed]; omega
    | esc => simp only [produced, consumed]; omega
    | bmp cp => have := putLen_bmp cp hp; simp only [produced, consumed]; omega
    | pair => simp only [produced, consumed]; omega

/-- parse_number copies an accepted number of at most 400 bytes into a
420-byte buffer, replacing its one '.' (the grammar admits at most one) by
the locale's decimal point of at most 8 bytes, then writes a NUL. -/
theorem number_fits (len dots dpl : Nat) (hlen : len ≤ 400) (hdots : dots ≤ 1) (hin : dots ≤ len)
    (hdpl : dpl ≤ 8) : len - dots + dots * dpl + 1 ≤ 420 := by
  have : dots = 0 ∨ dots = 1 := by omega
  rcases this with h | h <;> subst h <;> omega

/-! axl_mul_overflow (size_t count * size), the guard of axl_calloc and of
the parser's growable vectors. -/

def overflows (a b : Nat) : Bool := b != 0 && decide (a > maxU / b)

def sizeEdges : List Nat := [0, 1, 2, 3, 15, 16, 4294967295, 4294967296, maxU / 16, maxU / 16 + 1,
  maxU / 2, maxU / 2 + 1, maxU - 1, maxU]

theorem sizeBits : sizeBitsRows = [[64]] := by decide
theorem mulOverflowCoverage : mulOverflowRows.map (List.take 2) =
    sizeEdges.flatMap fun a => sizeEdges.map fun b => [a, b] := by decide
theorem mulOverflowTable : mulOverflowRows.all (fun r => r.length == 4 &&
    r[2]! == b2n (overflows r[0]! r[1]!) && r[3]! == (if overflows r[0]! r[1]! then 0 else r[0]! * r[1]!)) = true := by
  decide

/-- When axl_mul_overflow reports no overflow, the product fits in size_t. -/
theorem mul_fits (a b : Nat) (h : overflows a b = false) : a * b ≤ maxU := by
  simp only [overflows, Bool.and_eq_false_iff, bne_eq_false_iff_eq, decide_eq_false_iff_not,
    Nat.not_lt] at h
  rcases h with h | h
  · subst h; simp [maxU]
  · exact Nat.le_trans (Nat.mul_le_mul_right b h) (Nat.div_mul_le_self maxU b)

#print axioms stringEndCoverage
#print axioms stringEndTable
#print axioms strEnd_le
#print axioms strEnd_quote
#print axioms utf8LeadTable
#print axioms utf8ScanTable
#print axioms utf8PutTable
#print axioms putLen_bmp
#print axioms decode_fits
#print axioms number_fits
#print axioms sizeBits
#print axioms mulOverflowCoverage
#print axioms mulOverflowTable
#print axioms mul_fits
end AxlJson
