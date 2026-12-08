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
  AXL_TOKENIZER_CHECK build in test_tokenizer_stream: every edge relaxed is
  at most span long, no relaxation writes at or before the front of the last
  settle, and a0 lies on the backtrace of every reached position of the
  window, computed independently of settle's own window.
* End to end, test_tokenizer_stream compares the settling build with a
  whole-word Viterbi build on generated text, and the M0 gate compares the
  tokenizer with Hugging Face tokenizers.
-/
set_option maxRecDepth 10000
namespace AxlSettle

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
end AxlSettle
