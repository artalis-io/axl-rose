/-
Settling of the streaming tokenizer (src/model/tokenizer.c: relax, settle,
emit_path), as an abstract Viterbi lattice.

Positions of a word are naturals from its start b. `st y` is the best
predecessor of a reached position y (start[] in C), so the best path to y is
its backtrace `chain st b y`. While the forward pass is at `front`:
* every edge is at most `span` bytes long (pieces are at most max_piece
  bytes, an unknown character at most 4, span = max(max_piece, 4));
* positions up to front are final: relaxation only writes positions after
  the one it relaxes, and every position before front has been relaxed.
The final lattice `st'` (after the rest of the word) therefore agrees with
`st` up to front, and its edges are no longer than span.

Theorem `settle_sound`: if c lies on the backtrace of every reached position
in the window (front - span, front], then the final best path to the end of
the word (any reached position N ≥ front of the final lattice) ends with the
backtrace of c in the current lattice. So settle may emit the path to c
before reading further, which is what it does with c = a0, the deepest
common ancestor found by marking.

What ties this to the C code:
* `settle` computes a0 by marking. `walk` is a hand model of that loop, and
  `walk_sound` proves that its result lies on the backtrace of every
  marked position. `settle_walk_sound` composes that with `settle_sound`.
  settle then emits the best path up to a0, or up to the unknown run before
  it (a prefix of the same path, which the theorem also covers).
* The premises and the conclusion are checked at run time by the
  XLM_TOKENIZER_CHECK build in test_tokenizer_stream: every edge relaxed is
  at most span long, no relaxation writes at or before the front of the last
  settle, and a0 lies on the backtrace of every reached position of the
  window, computed independently of settle's own window.
* End to end, test_tokenizer_stream compares the settling build with a
  whole-word Viterbi build on generated text, and the M0 gate compares the
  tokenizer with Hugging Face tokenizers.

Unknown runs (namespace XlmFuse). Unigram::tokenize fuses consecutive
unknowns into one token (`fuse`, front to back; `groupSpec` looks the fused
bytes up). trace walks the path last edge first and carries the run it is
fusing (`traceStep`, a hand model of trace's loop; `groupC` looks up only
runs of at most max_piece bytes). Proved:
* `trace_fuse`: trace's tokens are fuse's; `group_eq`: the max_piece
  shortcut changes nothing, as no piece is longer.
* `fuse_cut`: emitting the path up to a node whose last edge is a piece
  (settle backs a0 over unknowns first) emits the first tokens of the whole.
* `run_emit_built`: settle may drop a run of unknowns longer than max_piece,
  keeping only its origins (`runAdd`, chunk by chunk); trace's merge of the
  run into what follows (`emitRun`, its ob/oe formulas) gives the tokens of
  the whole path.
* `trace_segments`: in checkpoint mode, tracing segment by segment with the
  carried run passed back gives the tokens of the whole path.

Checkpoint replay (namespace XlmReplay). relax is abstract: it writes only
(x, x + span] (`Frame`, the edge-length check of the checked build) and
updates y from x and y only (`Local`). `checkpoint_replay`: a segment
replayed from its checkpoint window [lo, hi] (lo ≤ f, every earlier relax
within hi), with the bytes regenerated only up to limit, holds the
whole-word lattice on [f, limit], which is all trace reads there.

Checkpoint 0 (namespace XlmRestart). defer_word saves only base, so the
first segment is replayed from base alone. `restart_same`: if the whole
word's best path passes through base (a settled node, settle_sound) and the
saved score is base's own, the replay has the same scores and predecessors
along every backtrace through base. `Viterbi` characterises what relax
computes in increasing order with its strict comparison; scores are an
abstract order with monotone addition (finite doubles under rounding).
-/
set_option maxRecDepth 10000
namespace XlmSettle

/-- Backtrace from x through st, down to the word start b. -/
def chain (st : Nat → Nat) (b x : Nat) : List Nat :=
  if h : b < x ∧ st x < x then x :: chain st b (st x) else [x]
termination_by x
decreasing_by exact h.2


theorem chain_eq (st : Nat → Nat) (b x : Nat) :
    chain st b x = if h : b < x ∧ st x < x then x :: chain st b (st x) else [x] := by
  conv => lhs; rw [chain]

/-- Positions up to front are final: their backtraces do not change. -/
theorem chain_final (st st' : Nat → Nat) (b front : Nat)
    (hfinal : ∀ y, b < y → y ≤ front → st' y = st y) :
    ∀ x, x ≤ front → chain st' b x = chain st b x := by
  intro x
  induction x using Nat.strongRecOn with
  | _ x ih =>
    intro hx
    rw [chain_eq st' b x, chain_eq st b x]
    by_cases hb : b < x
    · have he := hfinal x hb hx
      rw [he]
      by_cases hl : st x < x
      · rw [dif_pos ⟨hb, hl⟩, dif_pos ⟨hb, hl⟩, ih (st x) hl (by omega)]
      · rw [dif_neg (fun h => hl h.2), dif_neg (fun h => hl h.2)]
    · rw [dif_neg (fun h => hb h.1), dif_neg (fun h => hb h.1)]

/-- A position on a backtrace splits it: what follows it is its own backtrace. -/
theorem chain_suffix (st : Nat → Nat) (b c : Nat) :
    ∀ x, c ∈ chain st b x → ∃ pre, chain st b x = pre ++ chain st b c := by
  intro x
  induction x using Nat.strongRecOn with
  | _ x ih =>
    intro hc
    by_cases h : b < x ∧ st x < x
    · have hx : chain st b x = x :: chain st b (st x) := by rw [chain_eq, dif_pos h]
      rw [hx] at hc ⊢
      rcases List.mem_cons.mp hc with hc | hc
      · subst hc; exact ⟨[], by simp [hx]⟩
      · obtain ⟨pre, hp⟩ := ih (st x) h.2 hc
        exact ⟨x :: pre, by simp [hp]⟩
    · have hx : chain st b x = [x] := by rw [chain_eq, dif_neg h]
      rw [hx] at hc ⊢
      have : c = x := List.mem_singleton.mp hc
      subst this
      exact ⟨[], by simp [hx]⟩

/-- Settling is sound: the final best path ends with the backtrace of c. -/
theorem settle_sound (st st' : Nat → Nat) (reached reached' : Nat → Prop) (b front span c : Nat)
    (hspan : 1 ≤ span) (hb : b ≤ front)
    -- final lattice: edges into reached positions are short and come from reached positions
    (hedge : ∀ y, reached' y → b < y → st' y < y ∧ y ≤ st' y + span ∧ b ≤ st' y ∧ reached' (st' y))
    -- positions up to front are final
    (hfinal : ∀ y, b < y → y ≤ front → st' y = st y)
    (hreach : ∀ y, y ≤ front → reached' y → reached y)
    -- c lies on the backtrace of every reached position in (front - span, front]
    (hcommon : ∀ w, b ≤ w → w ≤ front → front < w + span → reached w → c ∈ chain st b w) :
    ∀ N, front ≤ N → reached' N → ∃ pre, chain st' b N = pre ++ chain st b c := by
  intro N
  induction N using Nat.strongRecOn with
  | _ N ih =>
    intro hN hr
    by_cases hle : N ≤ front
    · have : N = front := by omega
      subst this
      rw [chain_final st st' b N hfinal N (Nat.le_refl _)]
      exact chain_suffix st b c N (hcommon N hb (Nat.le_refl _) (by omega) (hreach N (Nat.le_refl _) hr))
    · have hbN : b < N := by omega
      obtain ⟨hlt, hlen, hby, hry⟩ := hedge N hr hbN
      have hx : chain st' b N = N :: chain st' b (st' N) := by rw [chain_eq, dif_pos ⟨hbN, hlt⟩]
      rw [hx]
      by_cases hy : st' N ≤ front
      · rw [chain_final st st' b front hfinal (st' N) hy]
        obtain ⟨pre, hp⟩ := chain_suffix st b c (st' N)
          (hcommon (st' N) hby hy (by omega) (hreach _ hy hry))
        exact ⟨N :: pre, by simp [hp]⟩
      · obtain ⟨pre, hp⟩ := ih (st' N) hlt (by omega) hry
        exact ⟨N :: pre, by simp [hp]⟩

/-- The window cannot be narrower. Word start 0, front 2, span 2, edges
0→1, 0→2, 1→3, with 0→2 the best path to 2. A window of span - 1 positions
holds only 2, whose backtrace is 2, 0; but the final best path to 3 is 3, 1, 0,
which does not pass through 2. The window of span positions, {1, 2}, has
common ancestor 0. -/
def stEx (y : Nat) : Nat := if y = 3 then 1 else 0

theorem narrow_window_unsound :
    chain stEx 0 2 = [2, 0] ∧ chain stEx 0 3 = [3, 1, 0] ∧ chain stEx 0 1 = [1, 0] := by
  refine ⟨?_, ?_, ?_⟩ <;> simp [chain, stEx]

/-! The marking walk of settle (hand model of the loop in tokenizer.c).

M lists the marked positions; C's `live` is its length. Every reached
position of the window starts marked. From x = front down to the word start
b, a marked x is unmarked; if it was the only mark, a0 = x; otherwise its best
predecessor st x is marked unless it already is. If the walk runs past b,
a0 = b (C's initial value).

`st` stands for start[] on the reached positions. Positions the walk never
visits do not affect it, so the theorems take st valid everywhere above b:
st y < y and b ≤ st y. -/

def walk (st : Nat → Nat) (b : Nat) (x : Nat) (M : List Nat) : Nat :=
  if x < b then b
  else if x ∈ M then
    if M.length = 1 then x
    else if h : x = 0 then b
    else walk st b (x - 1) (if st x ∈ M.erase x then M.erase x else st x :: M.erase x)
  else if h : x = 0 then b else walk st b (x - 1) M
termination_by x
decreasing_by all_goals omega

/-- The first node at or below x of the backtrace of r. -/
def anc (st : Nat → Nat) (b x r : Nat) : Nat :=
  if h : x < r ∧ b < r ∧ st r < r then anc st b x (st r) else r
termination_by r
decreasing_by exact h.2.2

theorem anc_eq (st : Nat → Nat) (b x r : Nat) :
    anc st b x r = if h : x < r ∧ b < r ∧ st r < r then anc st b x (st r) else r := by
  conv => lhs; rw [anc]

theorem anc_self (st : Nat → Nat) (b x r : Nat) (h : r ≤ x) : anc st b x r = r := by
  rw [anc_eq, dif_neg (by omega)]

theorem anc_mem (st : Nat → Nat) (b x : Nat) : ∀ r, anc st b x r ∈ chain st b r := by
  intro r
  induction r using Nat.strongRecOn with
  | _ r ih =>
    rw [anc_eq]
    split
    · rename_i h
      rw [chain_eq, dif_pos ⟨h.2.1, h.2.2⟩]
      exact List.mem_cons_of_mem _ (ih _ h.2.2)
    · rw [chain_eq]; split <;> simp

theorem base_mem (st : Nat → Nat) (b : Nat) (hv : ∀ y, b < y → st y < y)
    (hp : ∀ y, b < y → b ≤ st y) : ∀ r, b ≤ r → b ∈ chain st b r := by
  intro r
  induction r using Nat.strongRecOn with
  | _ r ih =>
    intro hr
    rw [chain_eq]
    by_cases h : b < r
    · rw [dif_pos ⟨h, hv r h⟩]
      exact List.mem_cons_of_mem _ (ih _ (hv r h) (hp r h))
    · rw [dif_neg (by omega)]
      have : r = b := by omega
      simp [this]

theorem anc_le (st : Nat → Nat) (b x : Nat) (hv : ∀ y, b < y → st y < y)
    (hp : ∀ y, b < y → b ≤ st y) (hx : b ≤ x) : ∀ r, b ≤ r → anc st b x r ≤ x := by
  intro r
  induction r using Nat.strongRecOn with
  | _ r ih =>
    intro hr
    rw [anc_eq]
    split
    · rename_i h; exact ih _ h.2.2 (hp r h.2.1)
    · rename_i h
      by_cases hbr : b < r
      · have := hv r hbr; omega
      · omega

/-- Moving the bound below a node the backtrace has already passed changes nothing. -/
theorem anc_pred (st : Nat → Nat) (b x : Nat) (hv : ∀ y, b < y → st y < y) (hx : b < x) :
    ∀ r, anc st b x r ≠ x → anc st b (x - 1) r = anc st b x r := by
  intro r
  induction r using Nat.strongRecOn with
  | _ r ih =>
    intro hne
    by_cases hr : r ≤ x - 1
    · rw [anc_self st b x r (by omega), anc_self st b (x - 1) r hr]
    · by_cases hrx : r = x
      · subst hrx; rw [anc_self st b r r (Nat.le_refl _)] at hne; exact absurd rfl hne
      · have hsr := hv r (by omega)
        rw [anc_eq st b x r, dif_pos ⟨by omega, by omega, hsr⟩] at hne ⊢
        rw [anc_eq st b (x - 1) r, dif_pos ⟨by omega, by omega, hsr⟩]
        exact ih _ hsr hne

/-- When the backtrace reaches x, below x it continues at st x. -/
theorem anc_at (st : Nat → Nat) (b x : Nat) (hv : ∀ y, b < y → st y < y) (hx : b < x) :
    ∀ r, anc st b x r = x → anc st b (x - 1) r = st x := by
  intro r
  induction r using Nat.strongRecOn with
  | _ r ih =>
    intro heq
    have hsx := hv x hx
    by_cases hrx : r = x
    · subst hrx
      rw [anc_eq st b (r - 1) r, dif_pos ⟨by omega, hx, hsx⟩, anc_self st b (r - 1) (st r) (by omega)]
    · by_cases hr : r < x
      · rw [anc_self st b x r (by omega)] at heq; omega
      · have hsr := hv r (by omega)
        rw [anc_eq st b x r, dif_pos ⟨by omega, by omega, hsr⟩] at heq
        rw [anc_eq st b (x - 1) r, dif_pos ⟨by omega, by omega, hsr⟩]
        exact ih _ hsr heq

/-- The walk's result lies on the backtrace of every position whose first
node at or below x is marked. -/
theorem walk_sound (st : Nat → Nat) (b : Nat) (hv : ∀ y, b < y → st y < y)
    (hp : ∀ y, b < y → b ≤ st y) (S : List Nat) (hS : ∀ r ∈ S, b ≤ r) :
    ∀ x M, (∀ r ∈ S, anc st b x r ∈ M) → ∀ r ∈ S, walk st b x M ∈ chain st b r := by
  intro x
  induction x using Nat.strongRecOn with
  | _ x ih =>
    intro M hM r hr
    have hbase : b ∈ chain st b r := base_mem st b hv hp r (hS r hr)
    -- below b, or at b with nothing left to walk, the result is b
    have below : ∀ M', x ≠ 0 → walk st b (x - 1) M' = b ∨ b < x := by
      intro M' hx0
      by_cases hbx : b < x
      · exact Or.inr hbx
      · left; rw [walk, if_pos (by omega)]
    rw [walk]
    by_cases hxb : x < b
    · rw [if_pos hxb]; exact hbase
    rw [if_neg hxb]
    by_cases hxM : x ∈ M
    · rw [if_pos hxM]
      by_cases h1 : M.length = 1
      · rw [if_pos h1]
        obtain ⟨a, rfl⟩ := List.length_eq_one_iff.mp h1
        have hax : x = a := by simpa using hxM
        have hra := hM r hr
        simp only [List.mem_singleton] at hra
        have key := anc_mem st b x r
        rw [hra, ← hax] at key
        exact key
      · rw [if_neg h1]
        by_cases h0 : x = 0
        · rw [dif_pos h0]; exact hbase
        rw [dif_neg h0]
        rcases below (if st x ∈ M.erase x then M.erase x else st x :: M.erase x) h0 with hb | hbx
        · rw [hb]; exact hbase
        apply ih (x - 1) (by omega) _ _ r hr
        intro r' hr'
        have hmem := hM r' hr'
        by_cases hax : anc st b x r' = x
        · rw [anc_at st b x hv hbx r' hax]
          split
          · assumption
          · exact List.mem_cons_self ..
        · rw [anc_pred st b x hv hbx r' hax]
          have : anc st b x r' ∈ M.erase x := (List.mem_erase_of_ne hax).mpr hmem
          split
          · exact this
          · exact List.mem_cons_of_mem _ this
    · rw [if_neg hxM]
      by_cases h0 : x = 0
      · rw [dif_pos h0]; exact hbase
      rw [dif_neg h0]
      rcases below M h0 with hb | hbx
      · rw [hb]; exact hbase
      apply ih (x - 1) (by omega) _ _ r hr
      intro r' hr'
      have hmem := hM r' hr'
      have hax : anc st b x r' ≠ x := fun h => hxM (h ▸ hmem)
      rw [anc_pred st b x hv hbx r' hax]; exact hmem

/-- settle's a0: the walk from front over the reached positions of the window
lies on the backtrace of each of them, which is settle_sound's premise. -/
theorem walk_common (st : Nat → Nat) (reached : Nat → Prop) (b front span : Nat)
    (hv : ∀ y, b < y → st y < y) (hp : ∀ y, b < y → b ≤ st y) (S : List Nat)
    (hS : ∀ r ∈ S, b ≤ r ∧ r ≤ front)
    (hcover : ∀ w, b ≤ w → w ≤ front → front < w + span → reached w → w ∈ S) :
    ∀ w, b ≤ w → w ≤ front → front < w + span → reached w → walk st b front S ∈ chain st b w := by
  intro w hbw hwf hspan hw
  apply walk_sound st b hv hp S (fun r hr => (hS r hr).1) front S _ w (hcover w hbw hwf hspan hw)
  intro r hr
  rw [anc_self st b front r (hS r hr).2]; exact hr

/-- Settling with settle's own a0 is sound: the final best path to the end
of the word ends with the backtrace of the walk's result. -/
theorem settle_walk_sound (st st' : Nat → Nat) (reached reached' : Nat → Prop)
    (b front span : Nat) (S : List Nat)
    (hspan : 1 ≤ span) (hb : b ≤ front)
    (hv : ∀ y, b < y → st y < y) (hp : ∀ y, b < y → b ≤ st y)
    (hedge : ∀ y, reached' y → b < y → st' y < y ∧ y ≤ st' y + span ∧ b ≤ st' y ∧ reached' (st' y))
    (hfinal : ∀ y, b < y → y ≤ front → st' y = st y)
    (hreach : ∀ y, y ≤ front → reached' y → reached y)
    (hS : ∀ r ∈ S, b ≤ r ∧ r ≤ front)
    (hcover : ∀ w, b ≤ w → w ≤ front → front < w + span → reached w → w ∈ S) :
    ∀ N, front ≤ N → reached' N → ∃ pre, chain st' b N = pre ++ chain st b (walk st b front S) :=
  settle_sound st st' reached reached' b front span (walk st b front S) hspan hb hedge hfinal hreach
    (walk_common st reached b front span hv hp S hS hcover)

#print axioms walk_sound
#print axioms walk_common
#print axioms settle_walk_sound
#print axioms chain_final
#print axioms chain_suffix
#print axioms settle_sound
#print axioms narrow_window_unsound
end XlmSettle

/-! Fusing unknowns (trace, emit_path, settle's dropped runs). -/
namespace XlmFuse

/-- Outer origins of some bytes (span_nonempty in C): whether any byte has a
non-empty origin, the first and last such origins, and the origin of the
first byte. -/
structure Span where
  has : Bool
  ob : Nat
  oe : Nat
  first : Nat
deriving DecidableEq

/-- The span of bytes a followed by bytes b. -/
def comb (a b : Span) : Span :=
  ⟨a.has || b.has, if a.has then a.ob else b.ob, if b.has then b.oe else a.oe, a.first⟩

theorem comb_assoc (a b c : Span) : comb (comb a b) c = comb a (comb b c) := by
  obtain ⟨ah, _, _, _⟩ := a; obtain ⟨bh, _, _, _⟩ := b; obtain ⟨ch, _, _, _⟩ := c
  cases ah <;> cases bh <;> cases ch <;> simp [comb]

/-- One edge of the best path: a piece (id) or an unknown character. -/
structure Edge where
  unk : Bool
  id : Nat
  bytes : List Nat
  sp : Span
deriving DecidableEq

/-- A token: id and outer origins; an origin-less token sits at its first byte. -/
def out (id : Nat) (s : Span) : Nat × Nat × Nat :=
  (id, if s.has then s.ob else s.first, if s.has then s.oe else s.first)

def tokOut (e : Edge) : Nat × Nat × Nat := out e.id e.sp

def spanL : List Edge → Span
  | [] => ⟨false, 0, 0, 0⟩
  | e :: es => if es = [] then e.sp else comb e.sp (spanL es)

theorem spanL_append : ∀ (a b : List Edge), a ≠ [] → b ≠ [] →
    spanL (a ++ b) = comb (spanL a) (spanL b)
  | [], _, h, _ => absurd rfl h
  | [e], b, _, hb => by simp [spanL, hb]
  | e :: f :: a, b, _, hb => by
    have ih := spanL_append (f :: a) b (by simp) hb
    simp only [List.cons_append, spanL, reduceCtorEq, if_false] at ih ⊢
    rw [ih, comb_assoc]

def bytesL (g : List Edge) : List Nat := (g.map Edge.bytes).flatten

section
variable (unkId maxPiece : Nat) (lookup : List Nat → Option Nat)

/-- Unigram::tokenize: a run of unknowns fuses into one token, the piece its
bytes spell if there is one, else unk. -/
def groupSpec (g : List Edge) : Nat × Nat × Nat := out ((lookup (bytesL g)).getD unkId) (spanL g)

/-- trace: the run's bytes are looked up only while at most max_piece long
(carry.long_ otherwise). -/
def groupC (g : List Edge) : Nat × Nat × Nat :=
  out (if (bytesL g).length ≤ maxPiece then (lookup (bytesL g)).getD unkId else unkId) (spanL g)

/-- No piece is longer than max_piece, so the shortcut changes nothing. -/
theorem group_eq (hv : ∀ bs : List Nat, maxPiece < bs.length → lookup bs = none) :
    groupC unkId maxPiece lookup = groupSpec unkId lookup := by
  funext g
  unfold groupC groupSpec
  split
  · rfl
  · rw [hv _ (by omega)]; rfl
end

section
variable (grp : List Edge → Nat × Nat × Nat)

/-- The tokens of a path, front to back, with the pending run of unknowns. -/
def fuseAux : Option (List Edge) → List Edge → List (Nat × Nat × Nat)
  | none, [] => []
  | some g, [] => [grp g]
  | none, e :: es => if e.unk then fuseAux (some [e]) es else tokOut e :: fuseAux none es
  | some g, e :: es =>
    if e.unk then fuseAux (some (g ++ [e])) es else grp g :: tokOut e :: fuseAux none es

def fuse (xs : List Edge) : List (Nat × Nat × Nat) := fuseAux grp none xs

/-- The leading run of unknowns of a path, and the rest. -/
def lead : List Edge → List Edge × List Edge
  | [] => ([], [])
  | e :: es => if e.unk then (e :: (lead es).1, (lead es).2) else ([], e :: es)

theorem lead_spec : ∀ xs : List Edge, (lead xs).1 ++ (lead xs).2 = xs ∧
    (∀ e ∈ (lead xs).1, e.unk = true) ∧ ((lead xs).2 = [] ∨ ∃ e r, (lead xs).2 = e :: r ∧ e.unk = false)
  | [] => by simp [lead]
  | e :: es => by
    have ih := lead_spec es
    by_cases h : e.unk
    · simp only [lead, h, if_true, List.cons_append, ih.1, List.mem_cons, forall_eq_or_imp, true_and]
      exact ⟨ih.2.1, ih.2.2⟩
    · simp [lead, h]

theorem fuseAux_some : ∀ (h rest g : List Edge), (∀ e ∈ h, e.unk = true) →
    (rest = [] ∨ ∃ e r, rest = e :: r ∧ e.unk = false) →
    fuseAux grp (some g) (h ++ rest) = grp (g ++ h) :: fuse grp rest
  | [], rest, g, _, hr => by
    rcases hr with rfl | ⟨e, r, rfl, he⟩
    · simp [fuseAux, fuse]
    · simp [fuseAux, fuse, he]
  | x :: h, rest, g, hu, hr => by
    have hx := hu x (List.mem_cons_self ..)
    have ih := fuseAux_some h rest (g ++ [x]) (fun e he => hu e (List.mem_cons_of_mem _ he)) hr
    simp only [List.cons_append, fuseAux, hx, if_true, ih, List.append_assoc, List.singleton_append,
      List.nil_append]

/-- A path is its leading run of unknowns, fused, then the rest. -/
theorem fuse_lead (xs : List Edge) (h : (lead xs).1 ≠ []) :
    fuse grp xs = grp (lead xs).1 :: fuse grp (lead xs).2 := by
  obtain ⟨happ, hu, hr⟩ := lead_spec xs
  conv => lhs; rw [← happ]
  match hl : (lead xs).1, h with
  | x :: l, _ =>
    have hx := hu x (by rw [hl]; exact List.mem_cons_self ..)
    rw [hl] at hu
    have := fuseAux_some grp l (lead xs).2 [x] (fun e he => hu e (List.mem_cons_of_mem _ he)) hr
    simp only [fuse, List.cons_append, fuseAux, hx, if_true, this, List.singleton_append,
      List.nil_append]

/-- One step of trace, last edge first: an unknown joins the pending run
(carry_absorb); a piece flushes the run before it. State: pending run and
the tokens after it. -/
def traceStep (e : Edge) : Option (List Edge) × List (Nat × Nat × Nat) →
    Option (List Edge) × List (Nat × Nat × Nat)
  | (none, o) => if e.unk then (some [e], o) else (none, tokOut e :: o)
  | (some g, o) => if e.unk then (some (e :: g), o) else (none, tokOut e :: grp g :: o)

/-- The pending run reaches the start of the word: flush it. -/
def traceFinish : Option (List Edge) × List (Nat × Nat × Nat) → List (Nat × Nat × Nat)
  | (none, o) => o
  | (some g, o) => grp g :: o

/-- What trace holds after the edges xs, with tokens o after them. -/
def state (xs : List Edge) (o : List (Nat × Nat × Nat)) : Option (List Edge) × List (Nat × Nat × Nat) :=
  if (lead xs).1 = [] then (none, fuse grp xs ++ o) else (some (lead xs).1, fuse grp (lead xs).2 ++ o)

theorem finish_state (xs : List Edge) (o : List (Nat × Nat × Nat)) :
    traceFinish grp (state grp xs o) = fuse grp xs ++ o := by
  unfold state
  split
  · rfl
  · rename_i h; simp [traceFinish, fuse_lead grp xs h]

theorem step_state (e : Edge) (xs : List Edge) (o : List (Nat × Nat × Nat)) :
    traceStep grp e (state grp xs o) = state grp (e :: xs) o := by
  obtain ⟨happ, _, _⟩ := lead_spec xs
  by_cases he : e.unk
  · unfold state
    by_cases hl : (lead xs).1 = []
    · have : (lead xs).2 = xs := by rw [hl] at happ; simpa using happ
      simp [hl, traceStep, he, lead, this]
    · simp [hl, traceStep, he, lead]
  · unfold state
    by_cases hl : (lead xs).1 = []
    · simp [hl, traceStep, he, lead, fuse, fuseAux]
    · simp [hl, traceStep, he, lead, fuse, fuseAux]
      have := fuse_lead grp xs hl
      simp only [fuse] at this
      rw [this]; rfl

theorem fold_state : ∀ (es zs : List Edge) (o : List (Nat × Nat × Nat)),
    es.foldr (traceStep grp) (state grp zs o) = state grp (es ++ zs) o
  | [], _, _ => rfl
  | e :: es, zs, o => by
    simp only [List.foldr_cons, List.cons_append]
    rw [fold_state es zs o, step_state]

theorem state_nil (o : List (Nat × Nat × Nat)) : state grp [] o = (none, o) := by
  simp [state, lead, fuse, fuseAux]

/-- trace, last edge first with a carried run, gives the tokens of the path
front to back with runs of unknowns fused. -/
theorem trace_fuse (es : List Edge) :
    traceFinish grp (es.foldr (traceStep grp) (none, [])) = fuse grp es := by
  rw [← state_nil grp [], fold_state, List.append_nil, finish_state, List.append_nil]

/-- Checkpoint mode (finish_deferred): segments are traced last first, the
carried run passing from each to the one before. -/
theorem trace_segments (segs : List (List Edge)) :
    traceFinish grp (segs.foldr (fun seg st => seg.foldr (traceStep grp) st) (none, [])) =
      fuse grp segs.flatten := by
  have : ∀ (ss : List (List Edge)) st, ss.foldr (fun seg st => seg.foldr (traceStep grp) st) st =
      ss.flatten.foldr (traceStep grp) st := by
    intro ss st
    induction ss with
    | nil => rfl
    | cons s ss ih => simp only [List.foldr_cons, ih, List.flatten_cons, List.foldr_append]
  rw [this, trace_fuse]

/-- settle emits the best path up to a node whose last edge is a piece (it
backs a0 over unknowns first): the tokens emitted then are the tokens of the
whole path that come first. -/
theorem fuse_cut (p q : List Edge) (e : Edge) (he : e.unk = false) :
    fuse grp (p ++ e :: q) = fuse grp (p ++ [e]) ++ fuse grp q := by
  have h1 : state grp (e :: q) [] = state grp [e] (fuse grp q) := by
    simp [state, lead, he, fuse, fuseAux]
  have h2 := fold_state grp p (e :: q) []
  have h3 := fold_state grp p [e] (fuse grp q)
  rw [h1, h3] at h2
  have := congrArg (traceFinish grp) h2
  rw [finish_state, finish_state, List.append_nil] at this
  exact this.symm
end

/-- trace with a dropped run (first && run->on): the run merges into a fused
unknown at the start of the rest, else stands alone before it. -/
def emitRun (unkId : Nat) (grp : List Edge → Nat × Nat × Nat) (rs : Span) (xs : List Edge) :
    List (Nat × Nat × Nat) :=
  if (lead xs).1 = [] then (unkId, if rs.has then rs.ob else rs.first, if rs.has then rs.oe else rs.first) :: fuse grp xs
  else
    let c := spanL (lead xs).1
    (unkId, if rs.has then rs.ob else if c.has then c.ob else rs.first,
      if c.has then c.oe else if rs.has then rs.oe else rs.first) :: fuse grp (lead xs).2

/-- settle's update of the dropped run with the next dropped bytes. -/
def runAdd (run c : Span) : Span :=
  if c.has then ⟨true, if run.has then run.ob else c.ob, c.oe, run.first⟩ else run

/-- Spans that agree on what they are used for: ob and oe matter only when
some byte has a non-empty origin. -/
def equiv (a b : Span) : Prop := a.has = b.has ∧ a.first = b.first ∧ (a.has = true → a.ob = b.ob ∧ a.oe = b.oe)

theorem runAdd_comb (run c : Span) : equiv (runAdd run c) (comb run c) := by
  obtain ⟨rh, _, _, _⟩ := run; obtain ⟨ch, _, _, _⟩ := c
  cases rh <;> cases ch <;> simp [runAdd, comb, equiv]

theorem comb_equiv (a b d : Span) (h : equiv a b) : equiv (comb a d) (comb b d) := by
  obtain ⟨ah, _, _, _⟩ := a; obtain ⟨bh, _, _, _⟩ := b; obtain ⟨dh, _, _, _⟩ := d
  simp only [equiv] at h
  obtain ⟨h1, h2, h3⟩ := h
  subst h1
  cases ah <;> cases dh <;> simp_all [comb, equiv]

theorem emitRun_equiv (unkId : Nat) (grp : List Edge → Nat × Nat × Nat) (a b : Span) (xs : List Edge)
    (h : equiv a b) : emitRun unkId grp a xs = emitRun unkId grp b xs := by
  obtain ⟨ah, _, _, _⟩ := a; obtain ⟨bh, _, _, _⟩ := b
  simp only [equiv] at h
  obtain ⟨h1, h2, h3⟩ := h
  subst h1
  cases ah <;> simp_all [emitRun]

theorem lead_run : ∀ (r xs : List Edge), (∀ e ∈ r, e.unk = true) →
    lead (r ++ xs) = (r ++ (lead xs).1, (lead xs).2)
  | [], _, _ => rfl
  | e :: r, xs, hu => by
    have he := hu e (List.mem_cons_self ..)
    simp [lead, he, lead_run r xs (fun x hx => hu x (List.mem_cons_of_mem _ hx))]

theorem bytesL_append (a b : List Edge) : bytesL (a ++ b) = bytesL a ++ bytesL b := by
  simp [bytesL]

/-- A run of unknowns longer than any piece can be dropped once its span is
kept: whatever follows, the tokens are those of the whole path. -/
theorem run_emit (unkId maxPiece : Nat) (lookup : List Nat → Option Nat)
    (hv : ∀ bs : List Nat, maxPiece < bs.length → lookup bs = none)
    (r xs : List Edge) (hr : r ≠ []) (hu : ∀ e ∈ r, e.unk = true) (hlong : maxPiece < (bytesL r).length) :
    emitRun unkId (groupSpec unkId lookup) (spanL r) xs = fuse (groupSpec unkId lookup) (r ++ xs) := by
  have hl := lead_run r xs hu
  have hne : (lead (r ++ xs)).1 ≠ [] := by rw [hl]; simp [hr]
  rw [fuse_lead _ _ hne, hl]
  have hlook : ∀ l, lookup (bytesL (r ++ l)) = none := fun l =>
    hv _ (by rw [bytesL_append, List.length_append]; omega)
  unfold emitRun groupSpec
  by_cases h0 : (lead xs).1 = []
  · simp only [h0, if_true, List.append_nil]
    have := hlook []
    simp only [List.append_nil] at this
    have hrest : (lead xs).2 = xs := by
      have := (lead_spec xs).1; rw [h0] at this; simpa using this
    simp [this, out, hrest]
  · simp only [h0, if_false]
    rw [hlook, spanL_append _ _ hr h0]
    obtain ⟨rh, _, _, _⟩ := spanL r; obtain ⟨ch, _, _, _⟩ := spanL (lead xs).1
    cases rh <;> cases ch <;> simp [out, comb]

/-- The same for trace as written: looked-up runs at most max_piece long. -/
theorem run_emit_c (unkId maxPiece : Nat) (lookup : List Nat → Option Nat)
    (hv : ∀ bs : List Nat, maxPiece < bs.length → lookup bs = none)
    (r xs : List Edge) (hr : r ≠ []) (hu : ∀ e ∈ r, e.unk = true) (hlong : maxPiece < (bytesL r).length) :
    emitRun unkId (groupC unkId maxPiece lookup) (spanL r) xs =
      fuse (groupSpec unkId lookup) (r ++ xs) := by
  rw [group_eq unkId maxPiece lookup hv]; exact run_emit unkId maxPiece lookup hv r xs hr hu hlong

/-- settle drops runs chunk by chunk, folding each chunk's span into the run
with runAdd; trace emits from that, and the tokens are those of the path. -/
theorem run_emit_built (unkId maxPiece : Nat) (lookup : List Nat → Option Nat)
    (hv : ∀ bs : List Nat, maxPiece < bs.length → lookup bs = none)
    (chunks : List (List Edge)) (r0 : List Edge) (hr0 : r0 ≠ []) (hc : ∀ c ∈ chunks, c ≠ [])
    (hu : ∀ e ∈ r0 ++ chunks.flatten, e.unk = true) (hlong : maxPiece < (bytesL r0).length)
    (xs : List Edge) :
    emitRun unkId (groupC unkId maxPiece lookup)
        (chunks.foldl (fun run c => runAdd run (spanL c)) (spanL r0)) xs =
      fuse (groupSpec unkId lookup) (r0 ++ chunks.flatten ++ xs) := by
  have key : ∀ (cs : List (List Edge)) (r : List Edge) (s : Span), r ≠ [] → (∀ c ∈ cs, c ≠ []) →
      equiv s (spanL r) → equiv (cs.foldl (fun run c => runAdd run (spanL c)) s) (spanL (r ++ cs.flatten)) := by
    intro cs
    induction cs with
    | nil => intro r s _ _ h; simpa using h
    | cons c cs ih =>
      intro r s hr hcs h
      have hc0 := hcs c (List.mem_cons_self ..)
      simp only [List.foldl_cons, List.flatten_cons, ← List.append_assoc]
      apply ih (r ++ c) _ (by simp [hr]) (fun x hx => hcs x (List.mem_cons_of_mem _ hx))
      rw [spanL_append _ _ hr hc0]
      have e1 := runAdd_comb s (spanL c)
      have e2 := comb_equiv s (spanL r) (spanL c) h
      obtain ⟨x1, x2, x3⟩ := e1; obtain ⟨y1, y2, y3⟩ := e2
      refine ⟨x1.trans y1, x2.trans y2, fun hh => ?_⟩
      obtain ⟨a1, a2⟩ := x3 hh
      obtain ⟨b1, b2⟩ := y3 (x1 ▸ hh)
      exact ⟨a1.trans b1, a2.trans b2⟩
  have heq := key chunks r0 (spanL r0) hr0 hc ⟨rfl, rfl, fun _ => ⟨rfl, rfl⟩⟩
  rw [emitRun_equiv _ _ _ _ xs heq]
  apply run_emit_c unkId maxPiece lookup hv _ xs (by simp [hr0]) hu
  rw [bytesL_append, List.length_append]; omega

#print axioms comb_assoc
#print axioms spanL_append
#print axioms group_eq
#print axioms fuse_lead
#print axioms trace_fuse
#print axioms trace_segments
#print axioms fuse_cut
#print axioms runAdd_comb
#print axioms run_emit
#print axioms run_emit_c
#print axioms run_emit_built
end XlmFuse

/-! Checkpoint mode: replaying a segment from its checkpoint (load_segment, finish_deferred). -/
namespace XlmReplay

section
variable {α : Type} (unset : α) (span : Nat)

def run (relax : Nat → (Nat → α) → (Nat → α)) (L : Nat → α) (xs : List Nat) : Nat → α :=
  xs.foldl (fun L x => relax x L) L

/-- Edges leaving x are at most span long: relax x writes only (x, x + span]. -/
def Frame (relax : Nat → (Nat → α) → (Nat → α)) : Prop :=
  ∀ x L y, ¬ (x < y ∧ y ≤ x + span) → relax x L y = L y
/-- relax x updates position y from positions x and y only (score[i], and
score/start at the end it compares). -/
def Local (relax : Nat → (Nat → α) → (Nat → α)) : Prop :=
  ∀ x (L L' : Nat → α) y, L x = L' x → L y = L' y → relax x L y = relax x L' y

theorem run_beyond (relax : Nat → (Nat → α) → (Nat → α)) (hf : Frame span relax) (hi : Nat) :
    ∀ (xs : List Nat) (L : Nat → α),
    (∀ x ∈ xs, x + span ≤ hi) → (∀ y, hi < y → L y = unset) → ∀ y, hi < y → run relax L xs y = unset
  | [], _, _, hL, y, hy => hL y hy
  | x :: xs, L, hx, hL, y, hy => by
    apply run_beyond relax hf hi xs (relax x L) (fun z hz => hx z (List.mem_cons_of_mem _ hz))
    · intro z hz
      have := hx x (List.mem_cons_self ..)
      rw [hf x L z (by omega)]; exact hL z hz
    · exact hy

/-- Relaxing positions of [f, limit) keeps two lattices that agree on
[f, limit] agreeing there, even when the replay's relax' sees only the
bytes up to limit (it agrees with relax on every position up to limit). -/
theorem run_agree (relax relax' : Nat → (Nat → α) → (Nat → α)) (hl : Local relax)
    (f limit : Nat) (htr : ∀ x L y, y ≤ limit → relax' x L y = relax x L y) :
    ∀ (zs : List Nat) (L L' : Nat → α), (∀ z ∈ zs, f ≤ z ∧ z ≤ limit) →
    (∀ y, f ≤ y → y ≤ limit → L y = L' y) →
    ∀ y, f ≤ y → y ≤ limit → run relax' L zs y = run relax L' zs y
  | [], _, _, _, h, y, hy, hyl => h y hy hyl
  | z :: zs, L, L', hz, h, y, hy, hyl => by
    have hz0 := hz z (List.mem_cons_self ..)
    apply run_agree relax relax' hl f limit htr zs (relax' z L) (relax z L')
      (fun w hw => hz w (List.mem_cons_of_mem _ hw)) _ y hy hyl
    intro w hw hwl
    rw [htr z L w hwl]
    exact hl z L L' w (h z hz0.1 hz0.2) (h w hw hwl)

theorem run_after (relax : Nat → (Nat → α) → (Nat → α)) (hf : Frame span relax) (limit : Nat) :
    ∀ (ws : List Nat) (L : Nat → α), (∀ w ∈ ws, limit ≤ w) → ∀ y, y ≤ limit → run relax L ws y = L y
  | [], _, _, _, _ => rfl
  | w :: ws, L, hw, y, hy => by
    have := hw w (List.mem_cons_self ..)
    simp only [run, List.foldl_cons]
    rw [show List.foldl (fun L x => relax x L) (relax w L) ws = run relax (relax w L) ws from rfl,
      run_after relax hf limit ws (relax w L) (fun v hv => hw v (List.mem_cons_of_mem _ hv)) y hy]
    exact hf w L y (by omega)

/-- Checkpoint mode. The forward pass relaxed xs (positions before f, each
with span bytes buffered after it, so within hi) from a lattice unset after
hi, and saved the window [lo, hi] with lo ≤ f. load_segment restores the
window, leaves the rest unset, regenerates the bytes up to limit and relaxes
zs (positions in [f, limit)) with relax'. Every position in [f, limit] then
holds what the whole-word pass gives once it has also relaxed ws (positions
from limit on): the backtrace that trace reads is the whole word's. -/
theorem checkpoint_replay (relax relax' : Nat → (Nat → α) → (Nat → α))
    (hf : Frame span relax) (hl : Local relax)
    (init : Nat → α) (xs zs ws : List Nat) (lo f hi limit : Nat) (hlo : lo ≤ f)
    (htr : ∀ x L y, y ≤ limit → relax' x L y = relax x L y)
    (hinit : ∀ y, hi < y → init y = unset) (hxs : ∀ x ∈ xs, x + span ≤ hi)
    (hzs : ∀ z ∈ zs, f ≤ z ∧ z ≤ limit) (hws : ∀ w ∈ ws, limit ≤ w) (y : Nat) (hy : f ≤ y) (hyl : y ≤ limit) :
    run relax' (fun p => if lo ≤ p ∧ p ≤ hi then run relax init xs p else unset) zs y =
      run relax init (xs ++ zs ++ ws) y := by
  have hfull := run_beyond unset span relax hf hi xs init hxs hinit
  rw [show run relax init (xs ++ zs ++ ws) = run relax (run relax (run relax init xs) zs) ws by
    simp [run, List.foldl_append]]
  rw [run_after span relax hf limit ws _ hws y hyl]
  apply run_agree relax relax' hl f limit htr zs _ _ hzs _ y hy hyl
  intro p hp _
  by_cases h : p ≤ hi
  · simp [show lo ≤ p by omega, h]
  · simp [h, hfull p (by omega)]
end

#print axioms run_beyond
#print axioms run_agree
#print axioms run_after
#print axioms checkpoint_replay
end XlmReplay

/-! Checkpoint 0: replaying the first segment from base alone (defer_word). -/
namespace XlmRestart

/-- A lattice: score, best predecessor (start[]), reached. -/
structure Lat where
  sc : Nat → Int
  st : Nat → Nat
  rc : Nat → Bool

section
variable (ed : Nat → Nat → Bool) (w : Nat → Nat → Int) (ad : Int → Int → Int)

/-- What relaxing every position from o in increasing order computes, with
the strict comparison of relax (cand > score[end]): y is reached iff an edge
comes from a reached position; its score is the best candidate, and start[y]
is the first position that attains it. -/
def Viterbi (o : Nat) (L : Lat) : Prop :=
  L.rc o = true ∧ ∀ y, o < y →
    (L.rc y = true ↔ ∃ x, o ≤ x ∧ x < y ∧ L.rc x = true ∧ ed x y = true) ∧
    (L.rc y = true → o ≤ L.st y ∧ L.st y < y ∧ L.rc (L.st y) = true ∧ ed (L.st y) y = true ∧
      L.sc y = ad (L.sc (L.st y)) (w (L.st y) y) ∧
      (∀ x, o ≤ x → x < y → L.rc x = true → ed x y = true → ad (L.sc x) (w x y) ≤ L.sc y) ∧
      (∀ x, o ≤ x → x < L.st y → L.rc x = true → ed x y = true → ad (L.sc x) (w x y) < L.sc y))

/-- y's backtrace in L passes through b. -/
inductive Reach (L : Lat) (b : Nat) : Nat → Prop
  | base : Reach L b b
  | step (y : Nat) : b < y → L.rc y = true → Reach L b (L.st y) → Reach L b y

theorem reach_ge (L : Lat) (b : Nat) : ∀ y, Reach L b y → b ≤ y := by
  intro y h
  induction h with
  | base => exact Nat.le_refl _
  | step y hy _ _ _ => exact Nat.le_of_lt hy

/-- Fewer origins can only lower scores (addition rounds monotonically). -/
theorem restart_le (hmono : ∀ a a' x, a ≤ a' → ad a x ≤ ad a' x)
    (F R : Lat) (w0 b : Nat) (hb : w0 ≤ b) (hF : Viterbi ed w ad w0 F) (hR : Viterbi ed w ad b R)
    (hFb : F.rc b = true) (hsc : R.sc b ≤ F.sc b) :
    ∀ n y, y ≤ n → b ≤ y → R.rc y = true → F.rc y = true ∧ R.sc y ≤ F.sc y := by
  intro n
  induction n with
  | zero => intro y hy hby _; have : y = b := by omega
            subst this; exact ⟨hFb, hsc⟩
  | succ n ih =>
    intro y hy hby hry
    by_cases hyb : y = b
    · subst hyb; exact ⟨hFb, hsc⟩
    have hlt : b < y := by omega
    obtain ⟨-, h2⟩ := hR.2 y hlt
    obtain ⟨hs1, hs2, hs3, hs4, hs5, -, -⟩ := h2 hry
    obtain ⟨hFx, hle⟩ := ih (R.st y) (by omega) hs1 hs3
    have hFy : F.rc y = true := ((hF.2 y (by omega)).1).2 ⟨R.st y, by omega, hs2, hFx, hs4⟩
    refine ⟨hFy, ?_⟩
    have := ((hF.2 y (by omega)).2 hFy).2.2.2.2.2.1 (R.st y) (by omega) hs2 hFx hs4
    rw [hs5]; exact Int.le_trans (hmono _ _ _ hle) this

/-- Checkpoint 0. When a word switches to checkpoints, the first checkpoint
holds only base, and its segment is replayed from base alone (R). The whole
word's lattice F (from the word start w0) has a final best path through
base, a settled node (settle_sound). Along every backtrace of F that passes
through base, R has the same scores and the same predecessors. -/
theorem restart_same (hmono : ∀ a a' x, a ≤ a' → ad a x ≤ ad a' x)
    (F R : Lat) (w0 b : Nat) (hb : w0 ≤ b) (hF : Viterbi ed w ad w0 F) (hR : Viterbi ed w ad b R)
    (hFb : F.rc b = true) (hsc : R.sc b = F.sc b) :
    ∀ y, Reach F b y → R.rc y = true ∧ R.sc y = F.sc y ∧ (b < y → R.st y = F.st y) := by
  have hle := restart_le ed w ad hmono F R w0 b hb hF hR hFb (by rw [hsc]; exact Int.le_refl _)
  intro y h
  induction h with
  | base => exact ⟨hR.1, hsc, fun h => absurd h (Nat.lt_irrefl _)⟩
  | step y hy hFy hp ih =>
    obtain ⟨ihr, ihs, -⟩ := ih
    have hpb := reach_ge F b _ hp
    obtain ⟨-, hFv⟩ := hF.2 y (by omega)
    obtain ⟨-, hp2, -, hp4, hp5, hp6, hp7⟩ := hFv hFy
    obtain ⟨hRi, hRv⟩ := hR.2 y hy
    have hRy : R.rc y = true := hRi.2 ⟨F.st y, hpb, hp2, ihr, hp4⟩
    obtain ⟨hq1, hq2, hq3, hq4, hq5, hq6, hq7⟩ := hRv hRy
    obtain ⟨-, hRle⟩ := hle y y (Nat.le_refl _) (by omega) hRy
    -- R's best is at least the candidate through F's predecessor, which F attains.
    have hge := hq6 (F.st y) hpb hp2 ihr hp4
    rw [ihs, ← hp5] at hge
    have hscy : R.sc y = F.sc y := Int.le_antisymm hRle hge
    refine ⟨hRy, hscy, fun _ => ?_⟩
    -- R's first argmax q: not after p (p attains R's best) ...
    have hqp : R.st y ≤ F.st y := by
      refine Nat.le_of_not_lt fun hlt => ?_
      have := hq7 (F.st y) hpb hlt ihr hp4
      rw [ihs, ← hp5, hscy] at this
      exact Int.lt_irrefl _ this
    -- ... and not before it (q attains F's best too, and p is F's first).
    have hpq : F.st y ≤ R.st y := by
      refine Nat.le_of_not_lt fun hlt => ?_
      obtain ⟨hFq, hqle⟩ := hle (R.st y) (R.st y) (Nat.le_refl _) hq1 hq3
      have h1 := hp7 (R.st y) (by omega) hlt hFq hq4
      have h2 := hmono _ _ (w (R.st y) y) hqle
      rw [← hq5, hscy] at h2
      exact Int.lt_irrefl _ (Int.lt_of_le_of_lt h2 h1)
    exact Nat.le_antisymm hqp hpq
end

#print axioms reach_ge
#print axioms restart_le
#print axioms restart_same
end XlmRestart
