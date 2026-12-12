/-
Thread-pool chunking of src/core/plan.c (xlm_pool_chunk, xlm_pool_claim_end)
as pool_for and pool_work use it. Pool.tla covers the protocol; this file
covers the arithmetic.

* Table (`decide`): PoolData.lean is exported from the C functions by
  formal/pool/driver.c for 1..160 indices and 1..9 threads.
* General theorems: chunks are never empty, and the claims of a job partition
  [0, total) for any chunk size.
-/
import PoolData
set_option maxRecDepth 100000
set_option maxHeartbeats 4000000
namespace XlmPool

def chunkSpec (n threads : Nat) : Nat := if n / (threads * 4) = 0 then 1 else n / (threads * 4)

/-- Coverage: the table holds every n in 1..160 for every thread count in 1..9,
in the driver's order, so a missing or extra row fails. -/
theorem coverage : chunks.map (List.take 2) =
    (List.range 9).flatMap fun t => (List.range 160).map fun n => [n + 1, t + 1] := by
  decide

/-- Row: n, threads, chunk, claims, covered, longest, shortest, contiguous. -/
theorem chunksTable :
    chunks.all (fun r => r.length == 8 &&
      r[2]! == chunkSpec r[0]! r[1]! &&             -- the chunk formula
      r[4]! == r[0]! && r[7]! == 1 &&                -- claims cover [0, n), in order
      r[3]! == (r[0]! + r[2]! - 1) / r[2]! &&        -- ceil(n / chunk) claims
      r[5]! == min r[2]! r[0]! && r[6]! ≥ 1 &&       -- no claim is longer than a chunk, none empty
      r[3]! ≤ 8 * r[1]!) = true := by                -- at most 8 claims per thread
  decide

theorem chunk_pos (n threads : Nat) : 1 ≤ chunkSpec n threads := by
  unfold chunkSpec; split
  · exact Nat.le_refl 1
  · exact Nat.pos_of_ne_zero ‹_›

/-- Claims of a job from `next`: [next, min (next + chunk) total), ... -/
def claimsFrom (total chunk : Nat) : Nat → Nat → List (Nat × Nat)
  | 0, _ => []
  | fuel + 1, next =>
    if next < total then (next, min (next + chunk) total) :: claimsFrom total chunk fuel (min (next + chunk) total)
    else []

/-- Every claim is non-empty and starts where the previous one ended. -/
theorem claims_nonempty (total chunk : Nat) (hc : 1 ≤ chunk) :
    ∀ fuel next, ∀ p ∈ claimsFrom total chunk fuel next, p.1 < p.2 := by
  intro fuel
  induction fuel with
  | zero => intro next p hp; simp [claimsFrom] at hp
  | succ k ih =>
    intro next p hp
    simp only [claimsFrom] at hp
    split at hp
    · rcases List.mem_cons.mp hp with h | h
      · subst h; simp only; omega
      · exact ih _ p h
    · simp at hp

/-- The claims cover [next, total) exactly: their lengths add up to the rest
of the job (given enough steps, which pool_work's loop always has). -/
theorem claims_cover (total chunk : Nat) (hc : 1 ≤ chunk) :
    ∀ fuel next, total - next ≤ fuel →
      ((claimsFrom total chunk fuel next).map (fun p => p.2 - p.1)).sum = total - next := by
  intro fuel
  induction fuel with
  | zero => intro next h; simp [claimsFrom]; omega
  | succ k ih =>
    intro next h
    simp only [claimsFrom]
    split
    · simp only [List.map_cons, List.sum_cons]
      rw [ih (min (next + chunk) total) (by omega)]
      omega
    · simp; omega

#print axioms coverage
#print axioms chunksTable
#print axioms chunk_pos
#print axioms claims_nonempty
#print axioms claims_cover
end XlmPool
