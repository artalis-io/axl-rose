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
* `settle` computes a0 by marking (not modelled here), and emits the best
  path up to a0 or up to the unknown run before it (a prefix of the same
  path, which the theorem also covers).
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

#print axioms chain_final
#print axioms chain_suffix
#print axioms settle_sound
#print axioms narrow_window_unsound
end AxlSettle
