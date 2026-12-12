/-
Bounds checks of the safetensors loader: src/core/bounds.c as
xlm_safetensors_parse (src/model/safetensors.c) calls it.

* Tables (`decide`): SafetensorsData.lean is exported from the C functions by
  formal/safetensors/driver.c, exhaustively over small domains and over edge
  values at the uint64 and 4 MiB limits.
* General theorems: properties of the specifications for all naturals. C's
  uint64_t arithmetic is modelled explicitly: products and the tiling cursor
  wrap modulo 2^64 (`% U`), and a subtraction is only evaluated after the
  comparison that makes it exact, as in the C code.

The parser's two loops are exported too: the shape product (xlm_st_shape,
specified by `shapeFold`) and the tiling walk over the sorted ranges
(xlm_st_tiles, `tilesSpec`). What remains in xlm_safetensors_parse is
straight-line: it forms base + begin only after xlm_st_range_ok, which is
reviewed against source-map.json.
-/
import SafetensorsData
set_option maxRecDepth 100000
set_option maxHeartbeats 4000000
namespace XlmSafetensors

def U : Nat := 18446744073709551616     -- 2^64
def maxU : Nat := 18446744073709551615  -- UINT64_MAX
def maxHeader : Nat := 4194304          -- XLM_ST_MAX_HEADER

def b2n (b : Bool) : Nat := if b then 1 else 0

/-- xlm_u64_mul_ok -/
def mulOk (a b : Nat) : Bool := b == 0 || decide (a ≤ maxU / b)
/-- xlm_st_header_ok -/
def headerOk (size h : Nat) : Bool :=
  decide (8 ≤ size) && decide (2 ≤ h) && decide (h ≤ maxHeader) && decide (h ≤ size - 8)
/-- xlm_st_range_ok: [b, e) in a data section of ds bytes, n elements of es bytes. -/
def rangeOk (b e ds n es : Nat) : Bool :=
  decide (b ≤ e) && decide (e ≤ ds) && mulOk n es && (e - b == (n * es) % U)
/-- xlm_st_tile: (accepted, cursor after). -/
def tileStep (c b s : Nat) : Bool × Nat := if b == c then (true, (c + s) % U) else (false, c)

/-! Coverage: each table holds its whole domain, in the driver's order. -/

def edges : List Nat := [0, 1, 2, 3, 4, 8, 4294967295, 4294967296, 4294967297,
  4611686018427387904, 4611686018427387906, 9223372036854775808, maxU / 4,
  maxU / 3, maxU / 3 + 1, maxU / 2, maxU / 2 + 1, maxU - 1, maxU]
def headerSizes : List Nat := [7, 8, 10, maxHeader + 7, maxHeader + 8, maxHeader + 9, maxU - 1, maxU]
def headerLengths : List Nat :=
  [0, 1, 2, maxHeader - 1, maxHeader, maxHeader + 1, maxU - 9, maxU - 8, maxU - 7, maxU]
def spans : List (List Nat) := [[0, 0, 0], [0, 8, 8], [0, 8, 16], [maxU - 8, maxU, maxU], [0, maxU, maxU]]
def counts : List Nat := [0, 2, 4611686018427387904, 4611686018427387906, 9223372036854775808,
  9223372036854775812, maxU / 4, maxU]

theorem headerCoverage : headerRows.map (List.take 2) =
    (List.range 21).flatMap fun s => (List.range 21).map fun h => [s, h] := by decide
theorem headerEdgeCoverage : headerEdgeRows.map (List.take 2) =
    headerSizes.flatMap fun s => headerLengths.map fun h => [s, h] := by decide
theorem mulCoverage : mulRows.map (List.take 2) =
    (List.range 16).flatMap fun a => (List.range 16).map fun b => [a, b] := by decide
theorem mulEdgeCoverage : mulEdgeRows.map (List.take 2) =
    edges.flatMap fun a => edges.map fun b => [a, b] := by decide
theorem rangeCoverage : rangeRows.map (List.take 5) =
    (List.range 5).flatMap fun b => (List.range 5).flatMap fun e => (List.range 5).flatMap fun ds =>
      (List.range 3).flatMap fun n => [2, 4].map fun es => [b, e, ds, n, es] := by decide
theorem rangeEdgeCoverage : rangeEdgeRows.map (List.take 5) =
    spans.flatMap fun s => counts.flatMap fun n => [2, 4].map fun es => s ++ [n, es] := by decide
theorem tileCoverage : tileRows.map (List.take 3) =
    (List.range 6).flatMap fun c => (List.range 6).flatMap fun b => (List.range 6).map fun s => [c, b, s] := by
  decide

/-! Tables: every exported row equals the specification. -/

theorem headerTable : (headerRows ++ headerEdgeRows).all (fun r => r.length == 3 &&
    r[2]! == b2n (headerOk r[0]! r[1]!)) = true := by decide
theorem mulTable : (mulRows ++ mulEdgeRows).all (fun r => r.length == 3 &&
    r[2]! == b2n (mulOk r[0]! r[1]!)) = true := by decide
theorem rangeTable : (rangeRows ++ rangeEdgeRows).all (fun r => r.length == 6 &&
    r[5]! == b2n (rangeOk r[0]! r[1]! r[2]! r[3]! r[4]!)) = true := by decide
theorem tileTable : tileRows.all (fun r => r.length == 5 &&
    r[3]! == b2n (tileStep r[0]! r[1]! r[2]!).1 && r[4]! == (tileStep r[0]! r[1]! r[2]!).2) = true := by
  decide

/-! General theorems. -/

/-- An accepted product does not wrap: C's uint64 product is the true one. -/
theorem mul_exact (a b : Nat) (h : mulOk a b = true) : a * b ≤ maxU := by
  simp only [mulOk, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  rcases h with h | h
  · subst h; simp [maxU]
  · exact Nat.le_trans (Nat.mul_le_mul_right b h) (Nat.div_mul_le_self maxU b)

theorem mul_no_wrap (a b : Nat) (h : mulOk a b = true) : a * b % U = a * b :=
  Nat.mod_eq_of_lt (by have := mul_exact a b h; simp only [maxU, U] at *; omega)

/-- An accepted header lies inside the file, and `size - 8` does not wrap. -/
theorem header_bounds (size h : Nat) (hok : headerOk size h = true) :
    8 ≤ size ∧ 2 ≤ h ∧ h ≤ maxHeader ∧ 8 + h ≤ size := by
  simp only [headerOk, Bool.and_eq_true, decide_eq_true_eq] at hok
  omega

/-- An accepted range is ordered, inside the data section, and holds exactly
the shape's bytes, computed without wraparound. -/
theorem range_bounds (b e ds n es : Nat) (hok : rangeOk b e ds n es = true) :
    b ≤ e ∧ e ≤ ds ∧ e - b = n * es ∧ n * es ≤ maxU := by
  simp only [rangeOk, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hok
  obtain ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩ := hok
  rw [mul_no_wrap n es h3] at h4
  exact ⟨h1, h2, h4, mul_exact n es h3⟩

/-- With both checks, every tensor's bytes lie inside the mapped file:
[8 + h + b, 8 + h + e) ⊆ [0, size). -/
theorem tensor_in_file (size h b e n es : Nat) (hh : headerOk size h = true)
    (hr : rangeOk b e (size - 8 - h) n es = true) : 8 + h + b ≤ 8 + h + e ∧ 8 + h + e ≤ size := by
  have := header_bounds size h hh
  have := range_bounds _ _ _ _ _ hr
  omega

/-- The shape loop: elems starts at 1 and is multiplied by each dimension
after xlm_u64_mul_ok accepts it. -/
def shapeFold : Nat → List Nat → Option Nat
  | acc, [] => some acc
  | acc, d :: ds => if mulOk acc d then shapeFold (acc * d % U) ds else none

def prod : List Nat → Nat
  | [] => 1
  | d :: ds => d * prod ds

/-- An accepted shape's element count is the true product of its dimensions. -/
theorem shape_exact : ∀ (ds : List Nat) (acc p : Nat), acc ≤ maxU →
    shapeFold acc ds = some p → p = acc * prod ds ∧ p ≤ maxU := by
  intro ds
  induction ds with
  | nil => intro acc p hacc h; simp only [shapeFold, Option.some.injEq] at h; subst h; simp [prod, hacc]
  | cons d ds ih =>
    intro acc p _ h
    simp only [shapeFold] at h
    split at h
    · rename_i hm
      rw [mul_no_wrap acc d hm] at h
      have := ih (acc * d) p (mul_exact acc d hm) h
      rw [prod, ← Nat.mul_assoc]
      exact this
    · simp at h

/-- The tiling loop over the ranges sorted by begin: each must start at the
cursor, which then moves past it (C: uint64 addition). -/
def tileRun : Nat → List (Nat × Nat) → Option Nat
  | c, [] => some c
  | c, r :: rs => if r.1 = c then tileRun ((c + r.2) % U) rs else none

/-- If every range passed xlm_st_range_ok (so begin + size ≤ data size) and
the loop ends at the data size, the ranges partition [c, ds): their sizes
add up, none starts before c, and each ends before the next begins. -/
theorem tiles_exact : ∀ (rs : List (Nat × Nat)) (c ds : Nat), ds ≤ maxU →
    (∀ r ∈ rs, r.1 + r.2 ≤ ds) → tileRun c rs = some ds →
    c + (rs.map Prod.snd).sum = ds ∧ (∀ r ∈ rs, c ≤ r.1) ∧
      rs.Pairwise (fun x y => x.1 + x.2 ≤ y.1) := by
  intro rs
  induction rs with
  | nil => intro c ds _ _ h; simp only [tileRun, Option.some.injEq] at h; simp [h]
  | cons r rs ih =>
    intro c ds hds hin h
    simp only [tileRun] at h
    split at h
    · rename_i hr
      have hle : r.1 + r.2 ≤ ds := hin r (List.mem_cons_self ..)
      have hmod : (c + r.2) % U = c + r.2 := Nat.mod_eq_of_lt (by simp only [maxU, U] at *; omega)
      rw [hmod] at h
      obtain ⟨hs, hge, hp⟩ := ih (c + r.2) ds hds (fun x hx => hin x (List.mem_cons_of_mem _ hx)) h
      refine ⟨?_, ?_, ?_⟩
      · simp only [List.map_cons, List.sum_cons]; omega
      · intro x hx
        rcases List.mem_cons.mp hx with hx | hx
        · subst hx; omega
        · have := hge x hx; omega
      · refine List.pairwise_cons.mpr ⟨fun x hx => ?_, hp⟩
        have := hge x hx; omega
    · simp at h

/-! The exported loops. -/

/-- xlm_st_shape over the first `rank` dimensions: (accepted, element count),
the count 0 when rejected (the driver's default). -/
def shapeSpec (rank : Nat) (ds : List Nat) : Bool × Nat :=
  match shapeFold 1 (ds.take rank) with
  | some p => (true, p)
  | none => (false, 0)

/-- xlm_st_tiles from cursor c: (index where the walk stopped, cursor there). -/
def tilesSpec : Nat → List (Nat × Nat) → Nat × Nat
  | c, [] => (0, c)
  | c, r :: rs => if r.1 = c then ((tilesSpec ((c + r.2) % U) rs).1 + 1, (tilesSpec ((c + r.2) % U) rs).2)
    else (0, c)

def pairs : List Nat → List (Nat × Nat)
  | a :: b :: rest => (a, b) :: pairs rest
  | _ => []

/-- Every list of length n over xs, first position most significant (the
driver's order). -/
def wordsOf (xs : List Nat) : Nat → List (List Nat)
  | 0 => [[]]
  | n + 1 => xs.flatMap fun a => (wordsOf xs n).map (a :: ·)

def big : List Nat := [1, 65536, 65537, maxU]
def lim : List Nat := [0, 1, maxU - 1, maxU]

theorem shapeCoverage : shapeRows.map (List.take 5) =
    (List.range 5).flatMap fun r => (wordsOf (List.range 4) r).map fun w =>
      r :: (w ++ List.replicate (4 - r) 0) := by decide
theorem shapeEdgeCoverage : shapeEdgeRows.map (List.take 5) =
    (edges.flatMap fun a => edges.map fun b => [2, a, b, 0, 0]) ++
      (wordsOf big 4).map (4 :: ·) := by decide
theorem tilesCoverage : tilesRows.map (List.take 7) =
    (List.range 4).flatMap fun n => (wordsOf (List.range 3) (2 * n)).map fun w =>
      n :: (w ++ List.replicate (6 - 2 * n) 0) := by decide
theorem tilesEdgeCoverage : tilesEdgeRows.map (List.take 7) =
    (wordsOf lim 4).map fun w => 2 :: (w ++ [0, 0]) := by decide

theorem shapeTable : (shapeRows ++ shapeEdgeRows).all (fun r => r.length == 7 &&
    r[5]! == b2n (shapeSpec r[0]! ((r.drop 1).take 4)).1 &&
    r[6]! == (shapeSpec r[0]! ((r.drop 1).take 4)).2) = true := by decide
theorem tilesTable : (tilesRows ++ tilesEdgeRows).all (fun r => r.length == 9 &&
    r[7]! == (tilesSpec 0 ((pairs ((r.drop 1).take 6)).take r[0]!)).1 &&
    r[8]! == (tilesSpec 0 ((pairs ((r.drop 1).take 6)).take r[0]!)).2) = true := by decide

/-- An accepted shape's element count is the true product of its dimensions. -/
theorem shape_elems (rank : Nat) (ds : List Nat) (p : Nat) (h : shapeSpec rank ds = (true, p)) :
    p = prod (ds.take rank) ∧ p ≤ maxU := by
  unfold shapeSpec at h
  split at h
  · rename_i q hq
    simp only [Prod.mk.injEq] at h
    obtain ⟨-, rfl⟩ := h
    have := shape_exact (ds.take rank) 1 q (by simp [maxU]) hq
    simpa using this
  · simp at h

/-- A walk that passes every range is the tiling loop accepting them. -/
theorem tiles_accept : ∀ (rs : List (Nat × Nat)) (c d : Nat),
    tilesSpec c rs = (rs.length, d) → tileRun c rs = some d := by
  intro rs
  induction rs with
  | nil => intro c d h; simp only [tilesSpec, Prod.mk.injEq] at h; simp [tileRun, h.2]
  | cons r rs ih =>
    intro c d h
    simp only [tilesSpec] at h
    split at h
    · rename_i hr
      simp only [List.length_cons, Prod.mk.injEq, Nat.add_right_cancel_iff] at h
      simp only [tileRun, hr, if_true]
      exact ih _ d (Prod.ext h.1 h.2)
    · simp at h

/-- The parser's acceptance: every range passed xlm_st_range_ok (inside the
data section of ds bytes), the walk passed all of them and stopped at ds.
Then the ranges partition the data section. -/
theorem tiles_partition (rs : List (Nat × Nat)) (ds : Nat) (hds : ds ≤ maxU)
    (hin : ∀ r ∈ rs, r.1 + r.2 ≤ ds) (h : tilesSpec 0 rs = (rs.length, ds)) :
    (rs.map Prod.snd).sum = ds ∧ rs.Pairwise (fun x y => x.1 + x.2 ≤ y.1) := by
  have := tiles_exact rs 0 ds hds hin (tiles_accept rs 0 ds h)
  exact ⟨by simpa using this.1, this.2.2⟩

/-- One entry: an accepted shape and range hold exactly the shape's bytes,
inside the data section. -/
theorem entry_bytes (rank : Nat) (dims : List Nat) (p b e ds es : Nat)
    (hs : shapeSpec rank dims = (true, p)) (hr : rangeOk b e ds p es = true) :
    e - b = prod (dims.take rank) * es ∧ b ≤ e ∧ e ≤ ds := by
  have h1 := shape_elems rank dims p hs
  have h2 := range_bounds b e ds p es hr
  refine ⟨?_, h2.1, h2.2.1⟩
  rw [h2.2.2.1, h1.1]

#print axioms headerCoverage
#print axioms headerEdgeCoverage
#print axioms mulCoverage
#print axioms mulEdgeCoverage
#print axioms rangeCoverage
#print axioms rangeEdgeCoverage
#print axioms tileCoverage
#print axioms headerTable
#print axioms mulTable
#print axioms rangeTable
#print axioms tileTable
#print axioms mul_exact
#print axioms header_bounds
#print axioms range_bounds
#print axioms tensor_in_file
#print axioms shape_exact
#print axioms tiles_exact
#print axioms shapeCoverage
#print axioms shapeEdgeCoverage
#print axioms tilesCoverage
#print axioms tilesEdgeCoverage
#print axioms shapeTable
#print axioms tilesTable
#print axioms shape_elems
#print axioms tiles_accept
#print axioms tiles_partition
#print axioms entry_bytes
end XlmSafetensors
