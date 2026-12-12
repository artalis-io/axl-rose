/-
Budget arithmetic of src/core/plan.c (xlm_pair_truncation, xlm_rerank_defaults,
xlm_pack_batch) and the passage policy of src/engine/session.c.

* Tables (`decide`): BudgetData.lean is exported from the C functions by
  formal/budget/driver.c over finite domains; each row must equal the
  specification below.
* General theorems (`omega`): properties of the specifications for all
  naturals.
-/
import BudgetData
set_option maxRecDepth 100000
set_option maxHeartbeats 4000000
namespace XlmBudget

/-! Longest-first pair truncation: Hugging Face tokenizers 0.23.3,
`TruncationStrategy::LongestFirst`, on the content budget `m`. -/

def lfLo (n1 n2 m : Nat) : Nat :=
  let lo := min n1 n2
  let hi := if lo > m then lo else max lo (m - lo)
  if lo + hi > m then m / 2 else lo

def lfHi (n1 n2 m : Nat) : Nat :=
  let lo := min n1 n2
  let hi := if lo > m then lo else max lo (m - lo)
  if lo + hi > m then m / 2 + m % 2 else hi

/-- Kept lengths of the first and second text. -/
def keep1 (n1 n2 m : Nat) : Nat :=
  if n1 + n2 ≤ m then n1 else min (if n1 > n2 then lfHi n1 n2 m else lfLo n1 n2 m) n1

def keep2 (n1 n2 m : Nat) : Nat :=
  if n1 + n2 ≤ m then n2 else min (if n1 > n2 then lfLo n1 n2 m else lfHi n1 n2 m) n2

/-! Coverage: each table holds exactly its whole domain, in the driver's order,
so a missing or extra row fails. -/

def truncationDomain : List (List Nat) :=
  (List.range 10).flatMap fun n1 => (List.range 10).flatMap fun n2 =>
    (List.range 12).map fun m => [n1, n2, m]

def sessions : List Nat := [2, 3, 5, 6, 7, 8, 64, 250, 260, 261, 262, 300, 1000, 1023, 1024, 1025,
  2048, 8192]
def given : List (List Nat) := [[0, 0], [0, 7], [64, 0], [64, 59], [6, 0], [1024, 0]]
def defaultsDomain : List (List Nat) := sessions.flatMap fun s => given.map fun g => s :: g

/-- Every count sequence of length 0..3 over 1..3 (first count varying
fastest), every budget 1..5 and every start. -/
def packingDomain : List (List Nat) :=
  (List.range 4).flatMap fun len => (List.range (3 ^ len)).flatMap fun code =>
    let c := (List.range 3).map fun k => if k < len then 1 + code / 3 ^ k % 3 else 0
    (List.range 5).flatMap fun b => (List.range (len + 1)).map fun first => [b + 1, first, len] ++ c

theorem truncationCoverage : truncation.map (List.take 3) = truncationDomain := by decide
theorem defaultsCoverage : defaults.map (List.take 3) = defaultsDomain := by decide
theorem packingCoverage : packing.map (List.take 6) = packingDomain := by decide

theorem truncationTable :
    truncation.all (fun r => r.length == 5 && keep1 r[0]! r[1]! r[2]! == r[3]! &&
      keep2 r[0]! r[1]! r[2]! == r[4]!) = true := by decide

/-- Never lengthens a text. -/
theorem keep_le (n1 n2 m : Nat) : keep1 n1 n2 m ≤ n1 ∧ keep2 n1 n2 m ≤ n2 := by
  unfold keep1 keep2; constructor <;> split <;> omega

/-- Fits: within the budget, nothing is cut. -/
theorem keep_fits (n1 n2 m : Nat) (h : n1 + n2 ≤ m) :
    keep1 n1 n2 m = n1 ∧ keep2 n1 n2 m = n2 := by
  unfold keep1 keep2; simp [h]

/-- Over the budget, the pair fills it exactly. -/
theorem keep_fills (n1 n2 m : Nat) (h : m < n1 + n2) :
    keep1 n1 n2 m + keep2 n1 n2 m = m := by
  simp only [keep1, keep2, lfLo, lfHi, Nat.not_le.mpr h, if_false]
  repeat' split
  all_goals omega

/-- The shorter text is kept whole while it fits in half the budget. -/
theorem keep_shorter (n1 n2 m : Nat) (h : n1 ≤ n2) (hs : 2 * n1 ≤ m) : keep1 n1 n2 m = n1 := by
  simp only [keep1, lfLo, lfHi]
  repeat' split
  all_goals omega

/-- When both are cut, their lengths differ by at most one. -/
theorem keep_balanced (n1 n2 m : Nat) (h : m < n1 + n2) (h1 : keep1 n1 n2 m < n1)
    (h2 : keep2 n1 n2 m < n2) :
    keep1 n1 n2 m ≤ keep2 n1 n2 m + 1 ∧ keep2 n1 n2 m ≤ keep1 n1 n2 m + 1 := by
  revert h1 h2
  simp only [keep1, keep2, lfLo, lfHi]
  repeat' split
  all_goals omega

/-! Rerank limits (xlm_rerank_defaults) and the passage policy. -/

def defMax (s mt : Nat) : Nat := if mt = 0 then min s 1024 else mt
def defQuery (s mt mq : Nat) : Nat :=
  if mq = 0 ∧ 6 ≤ defMax s mt then min (defMax s mt - 5) 256 else mq

theorem defaultsTable :
    defaults.all (fun r => r.length == 5 && defMax r[0]! r[1]! == r[3]! &&
      defQuery r[0]! r[1]! r[2]! == r[4]!) = true := by decide

/-- On any session of at least 6 tokens, the defaults pass xlm_rerank's
validation: 6 <= max_tokens <= session maximum, 1 <= query budget <= max - 5. -/
theorem defaults_valid (s : Nat) (h : 6 ≤ s) :
    6 ≤ defMax s 0 ∧ defMax s 0 ≤ s ∧ 1 ≤ defQuery s 0 0 ∧ defQuery s 0 0 + 5 ≤ defMax s 0 := by
  unfold defQuery defMax
  repeat' split
  all_goals omega

/-- Passage policy: the query keeps qn = min q mq tokens and the passage the
room left; with mq <= max - 5 (validated), the room is at least
one token and the pair, with its four special tokens, fits. -/
theorem passage_fits (q p max mq : Nat) (h : mq + 5 ≤ max) :
    1 ≤ max - 4 - min q mq ∧ min q mq + min p (max - 4 - min q mq) + 4 ≤ max := by omega

/-- The truncated flag is exact: set iff the query or the passage was cut. -/
theorem passage_flag (q p max mq : Nat) :
    (min q mq < q ∨ min p (max - 4 - min q mq) < p) ↔ (mq < q ∨ max - 4 - min q mq < p) := by
  omega

/-! Packed batches (xlm_pack_batch). -/

/-- Index after the batch that starts at `first`; `rows` counts the rows taken. -/
def packFrom (c : List Nat) (budget first : Nat) : Nat → Nat → Nat → Nat
  | 0, i, _ => i
  | fuel + 1, i, rows =>
    if i < c.length ∧ (i = first ∨ rows + c[i]! ≤ budget)
    then packFrom c budget first fuel (i + 1) (rows + c[i]!) else i

def pack (c : List Nat) (budget first : Nat) : Nat := packFrom c budget first c.length first 0

theorem packFrom_ge (c : List Nat) (budget first : Nat) :
    ∀ fuel i rows, i ≤ packFrom c budget first fuel i rows := by
  intro fuel
  induction fuel with
  | zero => intro i rows; simp [packFrom]
  | succ k ih =>
    intro i rows
    simp only [packFrom]
    split
    · exact Nat.le_trans (Nat.le_succ i) (ih (i + 1) _)
    · exact Nat.le_refl i

/-- Every batch takes at least one sequence, so packing always progresses. -/
theorem pack_progress (c : List Nat) (budget first : Nat) (h : first < c.length) :
    first < pack c budget first := by
  unfold pack
  obtain ⟨k, hk⟩ : ∃ k, c.length = k + 1 := ⟨c.length - 1, by omega⟩
  rw [hk]
  simp only [packFrom]
  rw [if_pos ⟨by omega, Or.inl trivial⟩]
  exact Nat.lt_of_lt_of_le (Nat.lt_succ_self first) (packFrom_ge c budget first k (first + 1) _)

theorem packingTable :
    packing.all (fun r => r.length == 7 &&
      pack ((List.take r[2]! [r[3]!, r[4]!, r[5]!])) r[0]! r[1]! == r[6]!) = true := by
  decide

#print axioms truncationCoverage
#print axioms defaultsCoverage
#print axioms packingCoverage
#print axioms truncationTable
#print axioms keep_le
#print axioms keep_fits
#print axioms keep_fills
#print axioms keep_shorter
#print axioms keep_balanced
#print axioms defaultsTable
#print axioms defaults_valid
#print axioms passage_fits
#print axioms passage_flag
#print axioms packingTable
#print axioms pack_progress
end XlmBudget
