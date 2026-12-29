module

public import Mathlib.Data.Fintype.CardEmbedding
public import Mathlib.Data.Nat.Factorial.Cast
public import Mathlib.Data.Rat.Defs
public import Mathlib.Tactic
public import Shomei.Geometry

/-!
# Ordered-triple sampling counts

This file formalises the counting statements behind the sampling paragraph of
the SHOMEI preprint: ordered distinct triples from a pool of `M` matches, the
all-inlier probability `P₃ = I(I-1)(I-2) / (M(M-1)(M-2))`, and the conditional
all-inlier fraction among surviving triples. The deterministic fact that every
all-inlier triple survives exact-arithmetic conflict screening is
`Shomei.all_inlier_triple_has_no_conflict` in `Shomei.Geometry`.
-/

@[expose] public section

namespace Shomei

/-- Ordered, pairwise-distinct triples from `Pool`. -/
abbrev OrderedTriple (Pool : Type*) := Fin 3 ↪ Pool

/-- Ordered distinct triples whose three matches all belong to `Inlier`. -/
abbrev AllInlierTriple (Pool : Type*) [DecidableEq Pool] (Inlier : Finset Pool) :=
  {e : OrderedTriple Pool // ∀ k, e k ∈ Inlier}

/-- Number of ordered distinct triples from a pool of size `M` is
`M (M - 1) (M - 2)`. -/
theorem card_orderedTriple (Pool : Type*) [Fintype Pool] :
    Fintype.card (OrderedTriple Pool) = (Fintype.card Pool).descFactorial 3 := by
  rw [Fintype.card_embedding_eq, Fintype.card_fin]

/-- Number of ordered distinct all-inlier triples is `I (I - 1) (I - 2)`. -/
theorem card_allInlierTriple {Pool : Type*} [Fintype Pool] [DecidableEq Pool]
    (Inlier : Finset Pool) :
    Fintype.card (AllInlierTriple Pool Inlier) = Inlier.card.descFactorial 3 := by
  classical
  let S := {x : Pool // x ∈ Inlier}
  have hS : Fintype.card S = Inlier.card := Fintype.card_coe Inlier
  let toS : AllInlierTriple Pool Inlier → (Fin 3 ↪ S) := fun e =>
    ⟨fun k => ⟨e.1 k, e.2 k⟩, by
      intro i j hij
      exact e.1.injective (congrArg Subtype.val hij)⟩
  let fromS : (Fin 3 ↪ S) → AllInlierTriple Pool Inlier := fun e =>
    ⟨⟨fun k => (e k).1, by
      intro i j hij
      exact e.injective (Subtype.ext hij)⟩, fun k => (e k).2⟩
  let equiv : AllInlierTriple Pool Inlier ≃ (Fin 3 ↪ S) :=
    { toFun := toS
      invFun := fromS
      left_inv := fun e => by ext k; rfl
      right_inv := fun e => by ext k; rfl }
  calc
    Fintype.card (AllInlierTriple Pool Inlier) = Fintype.card (Fin 3 ↪ S) :=
      Fintype.card_congr equiv
    _ = (Fintype.card S).descFactorial 3 := by
      rw [Fintype.card_embedding_eq, Fintype.card_fin]
    _ = Inlier.card.descFactorial 3 := by rw [hS]

/-- `n.descFactorial 3 = (n - 2)(n - 1)n` in the naturals. -/
theorem descFactorial_three (n : ℕ) :
    n.descFactorial 3 = (n - 2) * (n - 1) * n := by
  rw [Nat.descFactorial_succ, Nat.descFactorial_succ, Nat.descFactorial_one]
  ring

/-- Cast of the falling factorial to `ℚ`: `n(n-1)(n-2)`. -/
theorem cast_descFactorial_three (n : ℕ) :
    ((n.descFactorial 3 : ℕ) : ℚ) = (n : ℚ) * ((n : ℚ) - 1) * ((n : ℚ) - 2) := by
  by_cases h : n < 3
  · interval_cases n <;> norm_num [Nat.descFactorial_succ]
  · have hn3 : 3 ≤ n := Nat.le_of_not_lt h
    rw [descFactorial_three, Nat.cast_mul, Nat.cast_mul]
    have h1 : ((n - 1 : ℕ) : ℚ) = (n : ℚ) - 1 := by
      rw [Nat.cast_sub (by omega : 1 ≤ n)]
      norm_num
    have h2 : ((n - 2 : ℕ) : ℚ) = (n : ℚ) - 2 := by
      rw [Nat.cast_sub (by omega : 2 ≤ n)]
      norm_num
    rw [h1, h2]
    ring

/-- The all-inlier sampling probability `P₃` in the form used in the paper.
Lean's division on `ℚ` makes the identity hold also for pools of size below 3,
where both sides are zero; the paper uses it for `M ≥ 3`. -/
theorem all_inlier_probability {Pool : Type*} [Fintype Pool] [DecidableEq Pool]
    (Inlier : Finset Pool) :
    (Fintype.card (AllInlierTriple Pool Inlier) : ℚ) /
        (Fintype.card (OrderedTriple Pool) : ℚ) =
      ((Inlier.card : ℚ) * ((Inlier.card : ℚ) - 1) * ((Inlier.card : ℚ) - 2)) /
        ((Fintype.card Pool : ℚ) * ((Fintype.card Pool : ℚ) - 1) *
          ((Fintype.card Pool : ℚ) - 2)) := by
  rw [card_allInlierTriple, card_orderedTriple, cast_descFactorial_three,
    cast_descFactorial_three]

/-- Exact-arithmetic conflict screening of a triple: none of its three pairs
has a distance discrepancy above `2 * ε`. -/
def ConflictScreenedTriple {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {Pool : Type*} (ε : ℝ) (p b : Pool → E) (e : OrderedTriple Pool) : Prop :=
  ¬ Conflict ε (p (e 0)) (p (e 1)) (b (e 0)) (b (e 1)) ∧
    ¬ Conflict ε (p (e 0)) (p (e 2)) (b (e 0)) (b (e 2)) ∧
    ¬ Conflict ε (p (e 1)) (p (e 2)) (b (e 1)) (b (e 2))

/-- Every all-inlier triple survives exact-arithmetic conflict screening. -/
theorem all_inlier_triple_survives_conflict_screen {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] {Pool : Type*}
    {T : RigidMotion E} {ε : ℝ} {p b : Pool → E} (e : OrderedTriple Pool)
    (h : ∀ k, IsInlier ε T (p (e k)) (b (e k))) :
    ConflictScreenedTriple ε p b e :=
  all_inlier_triple_has_no_conflict (h (0 : Fin 3)) (h (1 : Fin 3)) (h (2 : Fin 3))

/-- A surviving triple is one accepted by a screening predicate. -/
abbrev SurvivorTriple (Pool : Type*) (Survives : OrderedTriple Pool → Prop) :=
  {e : OrderedTriple Pool // Survives e}

/-- All-inlier triples that also survive screening. -/
abbrev InlierSurvivorTriple (Pool : Type*) [DecidableEq Pool] (Inlier : Finset Pool)
    (Survives : OrderedTriple Pool → Prop) :=
  {e : OrderedTriple Pool // Survives e ∧ ∀ k, e k ∈ Inlier}

/-- If every all-inlier triple survives, the inlier-survivor count is the
all-inlier triple count. -/
theorem card_inlier_survivors {Pool : Type*} [Fintype Pool] [DecidableEq Pool]
    (Inlier : Finset Pool) (Survives : OrderedTriple Pool → Prop) [DecidablePred Survives]
    (hsurvive : ∀ e : AllInlierTriple Pool Inlier, Survives e.1) :
    Fintype.card (InlierSurvivorTriple Pool Inlier Survives) =
      Fintype.card (AllInlierTriple Pool Inlier) := by
  let equiv : AllInlierTriple Pool Inlier ≃ InlierSurvivorTriple Pool Inlier Survives :=
    { toFun := fun e => ⟨e.1, hsurvive e, e.2⟩
      invFun := fun e => ⟨e.1, e.2.2⟩
      left_inv := fun e => rfl
      right_inv := fun e => rfl }
  exact Fintype.card_congr equiv.symm

/-- Conditional all-inlier fraction among surviving triples is `P₃ / a`, where
`a` is the fraction of distinct triples that survive. -/
theorem screening_conditional_fraction {Pool : Type*} [Fintype Pool] [DecidableEq Pool]
    (Inlier : Finset Pool) (Survives : OrderedTriple Pool → Prop) [DecidablePred Survives]
    (hsurvive : ∀ e : AllInlierTriple Pool Inlier, Survives e.1)
    (hpos : 0 < Fintype.card (SurvivorTriple Pool Survives)) :
    (Fintype.card (InlierSurvivorTriple Pool Inlier Survives) : ℚ) /
        (Fintype.card (SurvivorTriple Pool Survives) : ℚ) =
      ((Fintype.card (AllInlierTriple Pool Inlier) : ℚ) /
          (Fintype.card (OrderedTriple Pool) : ℚ)) /
        ((Fintype.card (SurvivorTriple Pool Survives) : ℚ) /
          (Fintype.card (OrderedTriple Pool) : ℚ)) := by
  rw [card_inlier_survivors Inlier Survives hsurvive]
  have hBpos : 0 < Fintype.card (SurvivorTriple Pool Survives) := hpos
  have hB : ((Fintype.card (SurvivorTriple Pool Survives)) : ℚ) ≠ 0 := by
    exact_mod_cast Nat.ne_of_gt hBpos
  have hTpos : 0 < Fintype.card (OrderedTriple Pool) := by
    obtain ⟨⟨e, _⟩⟩ := Fintype.card_pos_iff.mp hBpos
    exact Fintype.card_pos_iff.mpr ⟨e⟩
  have hT : ((Fintype.card (OrderedTriple Pool)) : ℚ) ≠ 0 := by
    exact_mod_cast Nat.ne_of_gt hTpos
  field_simp [hB, hT]

end Shomei
