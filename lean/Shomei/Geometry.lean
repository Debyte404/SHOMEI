module

public import Mathlib.Analysis.Normed.Operator.LinearIsometry
public import Mathlib.Tactic

/-!
# Geometric conflict certificate

This file formalises the Euclidean distance implication behind SHOMEI's
conflict test (paper Proposition, `docs/MATH.md` section 2): two residual
inliers cannot have a pairwise distance discrepancy larger than `2 * ε`.
-/

@[expose] public section

namespace Shomei

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- A rigid motion: a linear isometry followed by a translation. -/
structure RigidMotion (E : Type*) [NormedAddCommGroup E] [NormedSpace ℝ E] where
  linear : E ≃ₗᵢ[ℝ] E
  translation : E

/-- Apply a rigid motion to a point. -/
def RigidMotion.apply (T : RigidMotion E) (x : E) : E :=
  T.linear x + T.translation

/-- Residual norm of a correspondence under a rigid motion. -/
def Residual (T : RigidMotion E) (p b : E) : ℝ :=
  ‖T.apply p - b‖

/-- A correspondence is an inlier when its residual is at most `ε`. -/
def IsInlier (ε : ℝ) (T : RigidMotion E) (p b : E) : Prop :=
  Residual T p b ≤ ε

/-- The pairwise conflict test: distance discrepancy exceeds `2 * ε`. -/
def Conflict (ε : ℝ) (p q b d : E) : Prop :=
  2 * ε < |‖p - q‖ - ‖b - d‖|

/-- Two inliers have distance discrepancy at most `2 * ε`. -/
theorem distance_discrepancy_le_of_inliers {T : RigidMotion E} {ε : ℝ}
    {p q b d : E} (hp : IsInlier ε T p b) (hq : IsInlier ε T q d) :
    |‖p - q‖ - ‖b - d‖| ≤ 2 * ε := by
  have hpq : T.apply p - T.apply q = T.linear (p - q) := by
    simp [RigidMotion.apply]
  have he1 : ‖T.apply p - b‖ ≤ ε := hp
  have he2 : ‖T.apply q - d‖ ≤ ε := hq
  have hnorm : ‖T.linear (p - q)‖ = ‖p - q‖ := T.linear.norm_map (p - q)
  have h1 : ‖b - d‖ ≤ ‖p - q‖ + 2 * ε := by
    have hbd : b - d = (T.apply p - T.apply q) - ((T.apply p - b) - (T.apply q - d)) := by
      abel
    rw [hpq] at hbd
    calc
      ‖b - d‖ = ‖T.linear (p - q) - ((T.apply p - b) - (T.apply q - d))‖ := by rw [hbd]
      _ ≤ ‖T.linear (p - q)‖ + ‖(T.apply p - b) - (T.apply q - d)‖ := norm_sub_le _ _
      _ ≤ ‖p - q‖ + (‖T.apply p - b‖ + ‖T.apply q - d‖) := by
        rw [hnorm]
        gcongr
        exact norm_sub_le _ _
      _ ≤ ‖p - q‖ + 2 * ε := by linarith
  have h2 : ‖p - q‖ ≤ ‖b - d‖ + 2 * ε := by
    have hpq' : p - q = T.linear.symm (T.apply p - T.apply q) := by
      rw [hpq]
      simp
    have hd : T.apply p - T.apply q =
        (b - d) + ((T.apply p - b) - (T.apply q - d)) := by
      abel
    calc
      ‖p - q‖ = ‖T.linear.symm (T.apply p - T.apply q)‖ := by rw [hpq']
      _ = ‖T.apply p - T.apply q‖ := T.linear.symm.norm_map _
      _ = ‖(b - d) + ((T.apply p - b) - (T.apply q - d))‖ := by rw [hd]
      _ ≤ ‖b - d‖ + ‖(T.apply p - b) - (T.apply q - d)‖ := norm_add_le _ _
      _ ≤ ‖b - d‖ + (‖T.apply p - b‖ + ‖T.apply q - d‖) := by
        gcongr
        exact norm_sub_le _ _
      _ ≤ ‖b - d‖ + 2 * ε := by linarith
  apply abs_le.2
  constructor <;> linarith

/-- A conflict rules out both correspondences being residual inliers. -/
theorem not_both_inliers_of_conflict {T : RigidMotion E} {ε : ℝ}
    {p q b d : E} (hconflict : Conflict ε p q b d) :
    ¬ (IsInlier ε T p b ∧ IsInlier ε T q d) := by
  rintro ⟨hp, hq⟩
  have h := distance_discrepancy_le_of_inliers hp hq
  exact (not_lt_of_ge h) hconflict

/-- Inlier pairs never pass the conflict test. -/
theorem not_conflict_of_inliers {T : RigidMotion E} {ε : ℝ}
    {p q b d : E} (hp : IsInlier ε T p b) (hq : IsInlier ε T q d) :
    ¬ Conflict ε p q b d :=
  fun h => not_both_inliers_of_conflict h ⟨hp, hq⟩

/-- Every all-inlier triple survives all three pairwise conflict checks. -/
theorem all_inlier_triple_has_no_conflict {T : RigidMotion E} {ε : ℝ}
    {p₀ p₁ p₂ b₀ b₁ b₂ : E}
    (h₀ : IsInlier ε T p₀ b₀) (h₁ : IsInlier ε T p₁ b₁) (h₂ : IsInlier ε T p₂ b₂) :
    ¬ Conflict ε p₀ p₁ b₀ b₁ ∧ ¬ Conflict ε p₀ p₂ b₀ b₂ ∧
      ¬ Conflict ε p₁ p₂ b₁ b₂ :=
  ⟨not_conflict_of_inliers h₀ h₁, not_conflict_of_inliers h₀ h₂,
    not_conflict_of_inliers h₁ h₂⟩

/-- A triple with at least one pairwise conflict cannot consist entirely of
residual inliers. -/
theorem conflicting_triple_not_all_inliers {T : RigidMotion E} {ε : ℝ}
    {p₀ p₁ p₂ b₀ b₁ b₂ : E}
    (h : Conflict ε p₀ p₁ b₀ b₁ ∨ Conflict ε p₀ p₂ b₀ b₂ ∨
      Conflict ε p₁ p₂ b₁ b₂) :
    ¬ (IsInlier ε T p₀ b₀ ∧ IsInlier ε T p₁ b₁ ∧ IsInlier ε T p₂ b₂) := by
  rintro ⟨h₀, h₁, h₂⟩
  rcases h with hc | hc | hc
  · exact not_both_inliers_of_conflict hc ⟨h₀, h₁⟩
  · exact not_both_inliers_of_conflict hc ⟨h₀, h₂⟩
  · exact not_both_inliers_of_conflict hc ⟨h₁, h₂⟩

end Shomei
