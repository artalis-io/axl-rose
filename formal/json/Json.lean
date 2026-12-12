/-
Bounds checks of the strict JSON parser (src/core/json.c): the closing-quote
scan, UTF-8 validation and encoding (src/core/bounds.c), and the allocation
size guard xlm_mul_overflow (src/core/foundation.c).

* Tables (`decide`): JsonData.lean is exported from the C functions by
  formal/json/driver.c. The UTF-8 rows summarise exhaustive scans run by the
  driver over every input of 1 to 4 bytes and every code point; the driver
  counts disagreements, and Lean checks the counts are zero and that the
  summary equals Unicode's Table 3-7.
* General theorems: the scan never passes the end of its input; the
  decoding loop of parse_string_raw, built from the exported step
  (xlm_json_string_step), never reads past the closing quote and never
  outgrows the buffer it allocates. parse_number's grammar is the exported
  transition function (xlm_json_number_next), checked against RFC 8259 for
  every state and byte; its scan loop is modelled and checked against the
  exported scans; an accepted number holds at most one '.', so its copy fits
  the 420-byte buffer. The copy loop itself is pinned by source-map.json.
-/
import JsonData
set_option maxRecDepth 100000
set_option maxHeartbeats 4000000
namespace XlmJson

def b2n (b : Bool) : Nat := if b then 1 else 0
def maxU : Nat := 18446744073709551615  -- SIZE_MAX on the 64-bit targets (sizeBits)

/-! Closing-quote scan (xlm_json_string_end). Bytes: 34 '"', 92 '\\'. -/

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

/-! UTF-8 validation (xlm_utf8_valid): Unicode 17.0 Table 3-7, well-formed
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

/-! UTF-8 encoding (xlm_utf8_put). -/

def putLen (cp : Nat) : Nat :=
  if cp < 0x80 then 1 else if cp < 0x800 then 2 else if cp < 0x10000 then 3 else 4

/-- Every code point 0..0x10FFFF: the runs of equal length cover the range
contiguously, the length is putLen, and the encoding validates back to that
length, except for the surrogates, which the parser never encodes. -/
theorem utf8PutTable : utf8PutRows = [[0, 0x80, 1, 1], [0x80, 0x800, 2, 1], [0x800, 0xD800, 3, 1],
    [0xD800, 0xE000, 3, 0], [0xE000, 0x10000, 3, 1], [0x10000, 0x110000, 4, 1]] := by decide

theorem putLen_bmp (cp : Nat) (h : cp < 0x10000) : putLen cp ≤ 3 := by
  unfold putLen; split <;> (try split) <;> (try split) <;> omega

/-! The decoder of parse_string_raw. It allocates the body length q - s plus
one byte (q from xlm_json_string_end), then repeats xlm_json_string_step
until the next byte is the quote. stringStepRows exports the step over five
input families (driver.c); bytes after the input are '0' (48) and 0x80 so that
a missing length check shows up as a step longer than avail. -/

/-- The input splits into the units strEnd steps over: a byte other than the
quote or backslash, or a backslash and the byte after it. -/
def chunked : List Nat → Bool
  | [] => true
  | [c] => c != 34 && c != 92
  | c :: x :: rest => if c = 34 then false else if c = 92 then chunked rest else chunked (x :: rest)

def pad12 (s : List Nat) : List Nat := s ++ List.replicate (12 - s.length) 48
def contB (d : Nat) : Nat := if d = 0 then 0x80 else if d = 1 then 34 else 92
def hexB : List Nat := [48, 68, 67, 70, 103]  -- 0 D C F g
/-- A row's 12 input bytes: bytes 0..7 and 8..11, little-endian. -/
def bytesOf (lo hi : Nat) : List Nat :=
  (List.range 8).map (fun k => lo / 256 ^ k % 256) ++ (List.range 4).map (fun k => hi / 256 ^ k % 256)
def stepDomain : List (List Nat) :=
  ((List.range 256).filter (· ≠ 34)).map (fun b0 => 4 :: pad12 [b0, 0x80, 0x80, 0x80]) ++
  [0x41, 0xC3, 0xE2, 0xED, 0xF0, 0xF4].flatMap (fun l => (List.range 4).flatMap fun a =>
    (List.range 27).map fun code =>
      (a + 1) :: pad12 [l, contB (code % 3), contB (code / 3 % 3), contB (code / 9)]) ++
  [1 :: pad12 [92, 110]] ++
  (List.range 256).map (fun b1 => 2 :: pad12 [92, b1]) ++
  (List.range 625).map (fun code =>
    6 :: pad12 ([92, 117] ++ (List.range 4).map fun k => hexB[code / 5 ^ k % 5]!)) ++
  (List.range 4).map (fun a => (a + 2) :: pad12 [92, 117]) ++
  [[68, 56, 48, 48], [68, 66, 70, 70]].flatMap (fun h => [11, 12].flatMap fun a =>
    [[92, 117], [92, 34], [34, 117]].flatMap fun m =>
      [[68, 67, 48, 48], [68, 70, 70, 70], [68, 66, 70, 70], [48, 48, 52, 49], [68, 56, 48, 48],
        [103, 48, 48, 48], [68, 67, 48, 34], [69, 48, 48, 48]].map fun l =>
        a :: ([92, 117] ++ h ++ m ++ l))

/-- A successful step reads 1..avail bytes, writes at most as many (and at
most 4), and its bytes are whole strEnd units: it ends neither inside an
escape nor past an unescaped quote. Row: avail, bytes (two numbers),
status, consumed, produced. -/
def stepGood (r : List Nat) : Bool :=
  r.length == 6 && (r[3]! != 0 || (decide (1 ≤ r[4]!) && decide (r[4]! ≤ r[0]!) &&
    decide (r[5]! ≤ r[4]!) && decide (r[5]! ≤ 4) && chunked ((bytesOf r[1]! r[2]!).take r[4]!)))

theorem stringStepCoverage :
    stringStepRows.map (fun r => r[0]! :: bytesOf r[1]! r[2]!) = stepDomain := by decide
theorem stringStepTable : stringStepRows.all stepGood = true := by decide

/-- Whole units in front do not change where the scan stops after them. -/
theorem chunked_append : ∀ (n : Nat) (a b : List Nat), a.length ≤ n → chunked a = true →
    strEnd (a ++ b) = a.length + strEnd b := by
  intro n
  induction n with
  | zero => intro a b h _; cases a with
    | nil => simp
    | cons _ _ => simp at h
  | succ n ih =>
    intro a b h hc
    match a with
    | [] => simp
    | [c] =>
      simp only [chunked, Bool.and_eq_true, bne_iff_ne, ne_eq] at hc
      cases b with
      | nil => simp [strEnd, hc.1]
      | cons x rest => simp [strEnd, hc.1, hc.2]; omega
    | c :: x :: rest =>
      simp only [List.length_cons] at h
      simp only [chunked] at hc
      by_cases h34 : c = 34
      · simp [h34] at hc
      · by_cases h92 : c = 92
        · rw [if_neg h34, if_pos h92] at hc
          have := ih rest b (by omega) hc
          simp only [List.cons_append, strEnd, List.length_cons]
          rw [if_neg h34, if_pos h92, this]; omega
        · rw [if_neg h34, if_neg h92] at hc
          have := ih (x :: rest) b (by simp only [List.length_cons]; omega) hc
          simp only [List.cons_append, strEnd, List.length_cons] at this ⊢
          rw [if_neg h34, if_neg h92, this]; omega

/-- Whole units concatenate to whole units. -/
theorem chunked_concat : ∀ (n : Nat) (a b : List Nat), a.length ≤ n → chunked a = true →
    chunked b = true → chunked (a ++ b) = true := by
  intro n
  induction n with
  | zero => intro a b h _ hb; cases a with
    | nil => simpa using hb
    | cons _ _ => simp at h
  | succ n ih =>
    intro a b h ha hb
    match a with
    | [] => simpa using hb
    | [c] =>
      simp only [chunked, Bool.and_eq_true, bne_iff_ne, ne_eq] at ha
      cases b with
      | nil => simp [chunked, ha.1, ha.2]
      | cons x rest => simp [chunked, ha.1, ha.2, hb]
    | c :: x :: rest =>
      simp only [List.length_cons] at h
      simp only [chunked] at ha
      by_cases h34 : c = 34
      · simp [h34] at ha
      · by_cases h92 : c = 92
        · rw [if_neg h34, if_pos h92] at ha
          have := ih rest b (by omega) ha hb
          simp only [List.cons_append, chunked]
          rw [if_neg h34, if_pos h92]; exact this
        · rw [if_neg h34, if_neg h92] at ha
          have := ih (x :: rest) b (by simp only [List.length_cons]; omega) ha hb
          simp only [List.cons_append, chunked] at this ⊢
          rw [if_neg h34, if_neg h92]; exact this

theorem chunked_flatten (ss : List (List Nat)) (h : ∀ s ∈ ss, chunked s = true) :
    chunked ss.flatten = true := by
  induction ss with
  | nil => rfl
  | cons s ss ih =>
    simp only [List.flatten_cons]
    exact chunked_concat _ s _ (Nat.le_refl _) (h s (List.mem_cons_self ..))
      (ih fun x hx => h x (List.mem_cons_of_mem _ hx))

/-- Steps that write at most what they read write at most the total read. -/
theorem written_le (steps : List (List Nat × Nat)) (h : ∀ st ∈ steps, st.2 ≤ st.1.length) :
    (steps.map Prod.snd).sum ≤ (steps.map fun st => st.1.length).sum := by
  induction steps with
  | nil => simp
  | cons st sts ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 := h st (List.mem_cons_self ..)
    have h2 := ih fun x hx => h x (List.mem_cons_of_mem _ hx)
    omega

/-- parse_string_raw's loop. Each step consumes a chunk of the remaining body
and writes at most its length (stringStepTable). However the body continues
after the steps taken so far, every byte read lies before the closing quote
strEnd found, and the bytes written plus the terminating NUL fit the
strEnd + 1 bytes allocated. -/
theorem decode_within (steps : List (List Nat × Nat)) (rest : List Nat)
    (h : ∀ st ∈ steps, chunked st.1 = true ∧ st.2 ≤ st.1.length) :
    (steps.map fun st => st.1.length).sum ≤ strEnd ((steps.map Prod.fst).flatten ++ rest) ∧
    (steps.map Prod.snd).sum + 1 ≤ strEnd ((steps.map Prod.fst).flatten ++ rest) + 1 := by
  have hc : chunked (steps.map Prod.fst).flatten = true :=
    chunked_flatten _ fun s hs => by
      obtain ⟨st, hst, rfl⟩ := List.mem_map.mp hs
      exact (h st hst).1
  have he := chunked_append _ _ rest (Nat.le_refl _) hc
  have hlen : (steps.map Prod.fst).flatten.length = (steps.map fun st => st.1.length).sum := by
    simp [List.length_flatten, List.map_map, Function.comp_def]
  have hw := written_le steps fun st hst => (h st hst).2
  constructor <;> omega

/-! The number grammar of parse_number: xlm_json_number_next (exported for
every state and byte), xlm_json_number_status, and the scan loop
xlm_json_number_scan. States: 0 start, 1 '-', 2 integer "0", 3 integer
[1-9][0-9]*, 4 '.', 5 fraction digits, 6 'e' or 'E', 7 exponent sign,
8 exponent digits; 9 stops. Bytes: 43 '+', 45 '-', 46 '.', 48..57 digits,
69 'E', 101 'e'. -/

def isDigit (c : Nat) : Bool := 48 ≤ c && c ≤ 57
def isE (c : Nat) : Bool := c == 101 || c == 69

/-- RFC 8259 section 6: number = [ minus ] int [ frac ] [ exp ];
int = zero / ( digit1-9 *DIGIT ); frac = decimal-point 1*DIGIT;
exp = e [ minus / plus ] 1*DIGIT. -/
def specNext (s c : Nat) : Nat :=
  match s with
  | 0 => if c == 45 then 1 else if c == 48 then 2 else if isDigit c then 3 else 9
  | 1 => if c == 48 then 2 else if isDigit c then 3 else 9
  | 2 => if c == 46 then 4 else if isE c then 6 else 9
  | 3 => if isDigit c then 3 else if c == 46 then 4 else if isE c then 6 else 9
  | 4 => if isDigit c then 5 else 9
  | 5 => if isDigit c then 5 else if isE c then 6 else 9
  | 6 => if c == 43 || c == 45 then 7 else if isDigit c then 8 else 9
  | 7 => if isDigit c then 8 else 9
  | 8 => if isDigit c then 8 else 9
  | _ => 9

/-- 0 a number; 1 no integer part; 2 '.' without digits; 3 exponent without digits. -/
def specStatus (s : Nat) : Nat :=
  if s = 2 ∨ s = 3 ∨ s = 5 ∨ s = 8 then 0 else if s = 4 then 2 else if s = 6 ∨ s = 7 then 3 else 1

/-- xlm_json_number_scan: run the transition function until it stops or the
input ends. Result: length accepted, final state. -/
def scan (s : Nat) : List Nat → Nat × Nat
  | [] => (0, s)
  | c :: cs => if specNext s c = 9 then (0, s) else ((scan (specNext s c) cs).1 + 1, (scan (specNext s c) cs).2)

def bytes8 (lo : Nat) : List Nat := (List.range 8).map fun k => lo / 256 ^ k % 256
def numAlpha : List Nat := [45, 48, 55, 46, 101, 43, 120]  -- - 0 7 . e + x
def numScanDomain : List (List Nat) :=
  (List.range 5).flatMap fun a => (List.range (7 ^ a)).map fun code =>
    a :: ((List.range a).map (fun k => numAlpha[code / 7 ^ k % 7]!) ++ List.replicate (8 - a) 49)

theorem numNextTable : numNextRows = (List.range 9).map fun s => (List.range 256).map (specNext s) := by
  decide
theorem numStatusTable : numStatusRows = (List.range 10).map fun s => [s, specStatus s] := by decide
theorem numScanCoverage : numScanRows.map (fun r => r[0]! :: bytes8 r[1]!) = numScanDomain := by decide
/-- The C loop agrees with scan; the bytes after avail are '1', so a loop
that read past avail would report a longer number than scan. -/
theorem numScanTable : numScanRows.all (fun r => r.length == 4 &&
    r[2]! == specStatus (scan 0 ((bytes8 r[1]!).take r[0]!)).2 &&
    r[3]! == (scan 0 ((bytes8 r[1]!).take r[0]!)).1) = true := by decide

/-- The grammar's examples: a whole number, a leading zero that stops, and
each kind of missing digits. -/
theorem numExamples :
    scan 0 [45, 48, 46, 53, 101, 43, 51] = (7, 8) ∧ scan 0 [48, 49] = (1, 2) ∧
    specStatus (scan 0 [49, 46]).2 = 2 ∧ specStatus (scan 0 [49, 69, 45]).2 = 3 ∧
    specStatus (scan 0 [45, 46]).2 = 1 := by decide

theorem scan_le : ∀ (xs : List Nat) (s : Nat), (scan s xs).1 ≤ xs.length
  | [], _ => by simp [scan]
  | c :: cs, s => by
    simp only [scan]
    split
    · simp
    · have := scan_le cs (specNext s c); simp only [List.length_cons]; omega

/-- The dots a number can hold on reaching state s: none before the
fraction (0..3), at most one from the '.' on (4..8, the exponent states
being reachable with or without a fraction). -/
def dotsMax (s : Nat) : Nat := if 4 ≤ s then 1 else 0

/-- A '.' moves from a state allowing none to one allowing one; any other
byte keeps or raises the bound. -/
theorem stepDots : (List.range 9).all (fun s => (List.range 256).all fun c =>
    decide (specNext s c ≤ 9) && (specNext s c == 9 ||
      if c == 46 then dotsMax s == 0 && dotsMax (specNext s c) == 1
      else decide (dotsMax s ≤ dotsMax (specNext s c)))) = true := by decide

theorem step_dots (s c : Nat) (hs : s < 9) (hc : c < 256) : specNext s c ≤ 9 ∧
    (specNext s c = 9 ∨ (c = 46 ∧ dotsMax s = 0 ∧ dotsMax (specNext s c) = 1) ∨
      (c ≠ 46 ∧ dotsMax s ≤ dotsMax (specNext s c))) := by
  have h := stepDots
  simp only [List.all_eq_true, List.mem_range, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨h1, h2⟩ := h s hs c hc
  refine ⟨h1, ?_⟩
  by_cases h46 : c = 46
  · subst h46
    simp only [Bool.or_eq_true, beq_iff_eq, if_true, Bool.and_eq_true] at h2
    rcases h2 with h2 | h2
    · exact Or.inl h2
    · exact Or.inr (Or.inl ⟨rfl, h2⟩)
  · have hne : (c == 46) = false := by simp [h46]
    simp only [hne, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at h2
    rcases h2 with h2 | h2
    · exact Or.inl h2
    · exact Or.inr (Or.inr ⟨h46, by simpa using h2⟩)

/-- Starting with k dots within the bound of state s, the dots after the
bytes the scan accepts stay within the bound of its final state. -/
theorem scan_dots : ∀ (xs : List Nat) (s k : Nat), s < 9 → k ≤ dotsMax s → (∀ c ∈ xs, c < 256) →
    k + (xs.take (scan s xs).1).count 46 ≤ dotsMax (scan s xs).2 ∧ (scan s xs).2 < 9
  | [], s, k, hs, hk, _ => by simp [scan, hs, hk]
  | c :: cs, s, k, hs, hk, hb => by
    have hc := hb c (List.mem_cons_self ..)
    obtain ⟨hle, hd⟩ := step_dots s c hs hc
    by_cases h9 : specNext s c = 9
    · simp [scan, h9, hs, hk]
    · simp only [scan, if_neg h9, List.take_succ_cons, List.count_cons, beq_iff_eq]
      rcases hd with hd | ⟨h46, h0, h1⟩ | ⟨h46, hm⟩
      · exact absurd hd h9
      · subst h46
        have ih := scan_dots cs (specNext s 46) (k + 1) (by omega) (by omega)
          (fun x hx => hb x (List.mem_cons_of_mem _ hx))
        simp only [if_true]
        exact ⟨by omega, ih.2⟩
      · have ih := scan_dots cs (specNext s c) k (by omega) (by omega)
          (fun x hx => hb x (List.mem_cons_of_mem _ hx))
        simp only [h46, if_false]
        exact ⟨by omega, ih.2⟩

/-- An accepted number holds at most one '.'. -/
theorem number_dots (xs : List Nat) (hb : ∀ c ∈ xs, c < 256) :
    (xs.take (scan 0 xs).1).count 46 ≤ 1 := by
  have h := (scan_dots xs 0 0 (by decide) (by decide) hb).1
  have : dotsMax (scan 0 xs).2 ≤ 1 := by unfold dotsMax; split <;> omega
  omega

/-- parse_number copies an accepted number of at most 400 bytes into a
420-byte buffer, replacing each '.' by the locale's decimal point of at
most 8 bytes, then writes a NUL. -/
theorem number_fits (len dots dpl : Nat) (hlen : len ≤ 400) (hdots : dots ≤ 1) (hin : dots ≤ len)
    (hdpl : dpl ≤ 8) : len - dots + dots * dpl + 1 ≤ 420 := by
  have : dots = 0 ∨ dots = 1 := by omega
  rcases this with h | h <;> subst h <;> omega

/-- The copy of whatever xlm_json_number_scan accepts fits the buffer. -/
theorem number_copy_fits (xs : List Nat) (dpl : Nat) (hb : ∀ c ∈ xs, c < 256)
    (hlen : (scan 0 xs).1 ≤ 400) (hdpl : dpl ≤ 8) :
    (scan 0 xs).1 - (xs.take (scan 0 xs).1).count 46 + (xs.take (scan 0 xs).1).count 46 * dpl + 1
      ≤ 420 := by
  have hin : (xs.take (scan 0 xs).1).count 46 ≤ (scan 0 xs).1 := by
    have := List.count_le_length (a := 46) (l := xs.take (scan 0 xs).1)
    have := List.length_take_le (scan 0 xs).1 xs
    omega
  exact number_fits _ _ _ hlen (number_dots xs hb) hin hdpl

/-! xlm_mul_overflow (size_t count * size), the guard of xlm_calloc and of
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

/-- When xlm_mul_overflow reports no overflow, the product fits in size_t. -/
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
#print axioms stringStepCoverage
#print axioms stringStepTable
#print axioms chunked_append
#print axioms chunked_concat
#print axioms chunked_flatten
#print axioms written_le
#print axioms decode_within
#print axioms numNextTable
#print axioms numStatusTable
#print axioms numScanCoverage
#print axioms numScanTable
#print axioms numExamples
#print axioms scan_le
#print axioms stepDots
#print axioms scan_dots
#print axioms number_dots
#print axioms number_fits
#print axioms number_copy_fits
#print axioms sizeBits
#print axioms mulOverflowCoverage
#print axioms mulOverflowTable
#print axioms mul_fits
end XlmJson
