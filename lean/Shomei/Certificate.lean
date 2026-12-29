module

public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Data.Finset.Card
public import Mathlib.Tactic
public import Shomei.Geometry

/-!
# Conflict-graph certificate bounds

This file formalises the combinatorial bounds of `docs/MATH.md` and the
Proposition of the SHOMEI preprint:

* cliques of the distance-conflict graph cannot contain two residual inliers,
  so a vertex-disjoint clique packing bounds the inlier count;
* under an injective ground-truth assignment, `n - |image(a)|` predictions are
  wrong (the collision floor);
* disjoint conflicting pairs plus the collision floor on the remaining vertices
  give the combined witness bound `|W| + |R| - |image(a|R)|`.

All statements are in exact real arithmetic and concern the stated assumptions.
-/

@[expose] public section

namespace Shomei

section GraphBounds

variable {ι : Type*} [DecidableEq ι] [Fintype ι]

/-- A family of pairwise vertex-disjoint finite sets. -/
def PairwiseDisjointFinsets (C : Finset (Finset ι)) : Prop :=
  ∀ ⦃A⦄, A ∈ C → ∀ ⦃B⦄, B ∈ C → A ≠ B → Disjoint A B

/-- A clique in an adjacency relation. -/
def IsClique (Adj : ι → ι → Prop) (A : Finset ι) : Prop :=
  ∀ ⦃u⦄, u ∈ A → ∀ ⦃v⦄, v ∈ A → u ≠ v → Adj u v

/-- An independent set in an adjacency relation. -/
def IsIndependent (Adj : ι → ι → Prop) (S : Finset ι) : Prop :=
  ∀ ⦃u⦄, u ∈ S → ∀ ⦃v⦄, v ∈ S → u ≠ v → ¬ Adj u v

omit [Fintype ι] in
/-- An independent set meets a clique in at most one vertex. -/
theorem card_inter_le_one_of_independent_of_clique {Adj : ι → ι → Prop} {S A : Finset ι}
    (hS : IsIndependent Adj S) (hA : IsClique Adj A) :
    (S ∩ A).card ≤ 1 := by
  rw [Finset.card_le_one]
  intro u hu v hv
  by_contra hne
  exact hS (Finset.mem_inter.mp hu).1 (Finset.mem_inter.mp hv).1 hne
    (hA (Finset.mem_inter.mp hu).2 (Finset.mem_inter.mp hv).2 hne)

omit [Fintype ι] in
/-- A clique contributes at least `|A| - 1` vertices outside any independent set. -/
theorem clique_sub_card_le_diff {Adj : ι → ι → Prop} {S A : Finset ι}
    (hS : IsIndependent Adj S) (hA : IsClique Adj A) :
    A.card - 1 ≤ (A \ S).card := by
  have hle := card_inter_le_one_of_independent_of_clique hS hA
  have hcard : (A \ S).card = A.card - (S ∩ A).card := Finset.card_sdiff
  omega

/-- Clique-packing bound: an independent set `S` has
`|S| + ∑_{A ∈ C} (|A| - 1) ≤ n` for any vertex-disjoint family of cliques `C`. -/
theorem clique_packing_bound {Adj : ι → ι → Prop} (C : Finset (Finset ι)) (S : Finset ι)
    (hclique : ∀ A ∈ C, IsClique Adj A) (hdisjoint : PairwiseDisjointFinsets C)
    (hindep : IsIndependent Adj S) :
    S.card + ∑ A ∈ C, (A.card - 1) ≤ Fintype.card ι := by
  classical
  have hdisj : (C : Set (Finset ι)).PairwiseDisjoint (fun A : Finset ι => A \ S) := by
    intro A hA B hB hne
    change Disjoint (A \ S) (B \ S)
    rw [Finset.disjoint_left]
    intro x hx hx'
    exact Finset.disjoint_left.mp (hdisjoint hA hB hne)
      (Finset.mem_sdiff.mp hx).1 (Finset.mem_sdiff.mp hx').1
  have hsubset : C.biUnion (fun A : Finset ι => A \ S) ⊆ Finset.univ \ S := by
    intro x hx
    rw [Finset.mem_biUnion] at hx
    obtain ⟨A, _, hx⟩ := hx
    exact Finset.mem_sdiff.mpr ⟨Finset.mem_univ x, (Finset.mem_sdiff.mp hx).2⟩
  have hsum : ∑ A ∈ C, (A \ S).card ≤ (Finset.univ \ S).card := by
    rw [← Finset.card_biUnion hdisj]
    exact Finset.card_le_card hsubset
  have hL : ∑ A ∈ C, (A.card - 1) ≤ ∑ A ∈ C, (A \ S).card :=
    Finset.sum_le_sum fun A hA => clique_sub_card_le_diff hindep (hclique A hA)
  have hcomp : (Finset.univ \ S).card = Fintype.card ι - S.card := by
    rw [Finset.card_sdiff, Finset.inter_univ, Finset.card_univ]
  have hSle : S.card ≤ Fintype.card ι := by
    rw [← Finset.card_univ]
    exact Finset.card_le_card (Finset.subset_univ S)
  omega

end GraphBounds

section GeometryCertificate

variable {ι : Type*} [DecidableEq ι] [Fintype ι]
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Conflict relation on indices of tentative source-target pairs. -/
def ConflictRel (ε : ℝ) (p b : ι → E) (u v : ι) : Prop :=
  u ≠ v ∧ Conflict ε (p u) (p v) (b u) (b v)

/-- The inliers of a rigid motion among the indexed pairs. -/
noncomputable def inlierSet (T : RigidMotion E) (ε : ℝ) (p b : ι → E) : Finset ι := by
  classical
  exact Finset.univ.filter fun i => IsInlier ε T (p i) (b i)

omit [DecidableEq ι] in
@[simp] theorem mem_inlierSet {T : RigidMotion E} {ε : ℝ} {p b : ι → E} {i : ι} :
    i ∈ inlierSet T ε p b ↔ IsInlier ε T (p i) (b i) := by
  classical
  simp [inlierSet]

omit [DecidableEq ι] in
/-- Residual inliers form an independent set in the distance-conflict graph. -/
theorem inlierSet_isIndependent {T : RigidMotion E} {ε : ℝ} {p b : ι → E} :
    IsIndependent (ConflictRel ε p b) (inlierSet T ε p b) := by
  intro u hu v hv _ hadj
  exact not_both_inliers_of_conflict hadj.2
    ⟨(mem_inlierSet.mp hu), (mem_inlierSet.mp hv)⟩

/-- **Paper Proposition.** For any vertex-disjoint family `C` of cliques of the
conflict graph, every rigid motion has at most `n - ∑ (|C| - 1)` inliers. -/
theorem rigid_inlier_upper_bound {T : RigidMotion E} {ε : ℝ} {p b : ι → E}
    (C : Finset (Finset ι))
    (hclique : ∀ A ∈ C, IsClique (ConflictRel ε p b) A)
    (hdisjoint : PairwiseDisjointFinsets C) :
    (inlierSet T ε p b).card ≤ Fintype.card ι - ∑ A ∈ C, (A.card - 1) := by
  have h := clique_packing_bound C (inlierSet T ε p b) hclique hdisjoint
    (inlierSet_isIndependent (T := T) (ε := ε) (p := p) (b := b))
  omega

/-- For any clique packing, at least `∑ (|A| - 1)` correspondences are residual
outliers under every rigid motion. -/
theorem residual_certificate_outlier_bound {T : RigidMotion E} {ε : ℝ} {p b : ι → E}
    (C : Finset (Finset ι))
    (hclique : ∀ A ∈ C, IsClique (ConflictRel ε p b) A)
    (hdisjoint : PairwiseDisjointFinsets C) :
    ∑ A ∈ C, (A.card - 1) ≤ (Finset.univ \ inlierSet T ε p b).card := by
  have h := clique_packing_bound C (inlierSet T ε p b) hclique hdisjoint
    (inlierSet_isIndependent (T := T) (ε := ε) (p := p) (b := b))
  have hcomp : (Finset.univ \ inlierSet T ε p b).card =
      Fintype.card ι - (inlierSet T ε p b).card := by
    rw [Finset.card_sdiff, Finset.inter_univ, Finset.card_univ]
  omega

/-- **Fixed-order consensus skip rule.** If the certificate upper bound
`n - L` is no larger than the incumbent support `s`, a candidate cannot
strictly improve the objective. -/
theorem skip_candidate_of_certificate_bound {T : RigidMotion E} {ε : ℝ}
    {p b : ι → E} (C : Finset (Finset ι))
    (hclique : ∀ A ∈ C, IsClique (ConflictRel ε p b) A)
    (hdisjoint : PairwiseDisjointFinsets C) {s : ℕ}
    (hincumbent : Fintype.card ι - ∑ A ∈ C, (A.card - 1) ≤ s) :
    (inlierSet T ε p b).card ≤ s :=
  le_trans (rigid_inlier_upper_bound C hclique hdisjoint) hincumbent

end GeometryCertificate

section CollisionFloor

variable {ι β : Type*} [DecidableEq ι] [Fintype ι] [DecidableEq β]

omit [DecidableEq ι] [Fintype ι] in
/-- Collision floor on a subset `R`: restricted to `R`, at most `|image a|`
predictions can be correct under an injective ground-truth assignment `g`. -/
theorem collision_floor_on_subset (g a : ι → β) (hg : Function.Injective g)
    (R : Finset ι) :
    R.card - (R.image a).card ≤ (R.filter fun i => a i ≠ g i).card := by
  classical
  let C := R.filter fun i => a i = g i
  let E := R.filter fun i => a i ≠ g i
  have hpart : C.card + E.card = R.card := by
    simpa [C, E] using
      (Finset.card_filter_add_card_filter_not (s := R) (p := fun i => a i = g i))
  have hC : C.card ≤ (R.image a).card := by
    have hinj : Set.InjOn a (C : Set ι) := by
      intro i hi j hj hij
      have hi' : a i = g i := by
        simpa [C] using (Finset.mem_filter.mp hi).2
      have hj' : a j = g j := by
        simpa [C] using (Finset.mem_filter.mp hj).2
      apply hg
      rw [← hi', ← hj']
      exact hij
    have hcard : (C.image a).card = C.card := Finset.card_image_iff.mpr hinj
    rw [← hcard]
    exact Finset.card_le_card (Finset.image_subset_image (Finset.filter_subset _ _))
  change R.card - (R.image a).card ≤ E.card
  omega

omit [DecidableEq ι] in
/-- **Collision floor.** Under an injective ground-truth assignment, using `m`
distinct target IDs leaves at least `n - m` wrong predictions. -/
theorem collision_floor (g a : ι → β) (hg : Function.Injective g) :
    Fintype.card ι - (Finset.univ.image a).card ≤
      (Finset.univ.filter fun i => a i ≠ g i).card := by
  have h := collision_floor_on_subset (ι := ι) g a hg Finset.univ
  simpa [Finset.card_univ] using h

end CollisionFloor

section CombinedWitness

variable {ι β : Type*} [DecidableEq ι] [Fintype ι] [DecidableEq β]

/-- The two endpoints of an ordered correspondence pair. -/
def pairEndpoints (e : ι × ι) : Finset ι := {e.1, e.2}

/-- All vertices covered by a family of conflict pairs. -/
def witnessVertices (W : Finset (ι × ι)) : Finset ι :=
  W.biUnion pairEndpoints

/-- Vertices left after removing all endpoints of conflict pairs. -/
def witnessRemaining (W : Finset (ι × ι)) : Finset ι :=
  Finset.univ \ witnessVertices W

/-- The combined lower bound `|W| + |R| - |image(a|R)|` of `docs/MATH.md` section 3. -/
def combinedWitnessBound (W : Finset (ι × ι)) (a : ι → β) : ℕ :=
  W.card + ((witnessRemaining W).card - ((witnessRemaining W).image a).card)

/-- **Combined witness.** Disjoint not-both-correct pairs plus the collision floor
on the unpaired vertices bound the total number of errors. -/
theorem combined_witness_bound (g a : ι → β) (hg : Function.Injective g)
    (W : Finset (ι × ι))
    (hpair : ∀ e ∈ W, ¬ (a e.1 = g e.1 ∧ a e.2 = g e.2))
    (hdisjoint : ∀ e ∈ W, ∀ f ∈ W, e ≠ f →
      Disjoint (pairEndpoints e) (pairEndpoints f)) :
    combinedWitnessBound W a ≤ (Finset.univ.filter fun i => a i ≠ g i).card := by
  classical
  let U := witnessVertices W
  let R := witnessRemaining W
  let Wrong := Finset.univ.filter fun i => a i ≠ g i
  have hUcard : W.card ≤ (Wrong ∩ U).card := by
    have hterm : ∀ e ∈ W, 1 ≤ (Wrong ∩ pairEndpoints e).card := by
      intro e he
      have hnot := hpair e he
      by_cases h1 : a e.1 = g e.1
      · have h2 : a e.2 ≠ g e.2 := fun h2 => hnot ⟨h1, h2⟩
        have hmem : e.2 ∈ Wrong ∩ pairEndpoints e := by
          refine Finset.mem_inter.mpr ⟨?_, ?_⟩
          · simp [Wrong, h2]
          · simp [pairEndpoints]
        exact Finset.card_pos.mpr ⟨e.2, hmem⟩
      · have hmem : e.1 ∈ Wrong ∩ pairEndpoints e := by
          refine Finset.mem_inter.mpr ⟨?_, ?_⟩
          · simp [Wrong, h1]
          · simp [pairEndpoints]
        exact Finset.card_pos.mpr ⟨e.1, hmem⟩
    have hsum1 : W.card ≤ ∑ e ∈ W, (Wrong ∩ pairEndpoints e).card := by
      calc
        W.card = ∑ e ∈ W, 1 := by simp
        _ ≤ ∑ e ∈ W, (Wrong ∩ pairEndpoints e).card := Finset.sum_le_sum hterm
    have hdisj : (W : Set (ι × ι)).PairwiseDisjoint
        (fun e => Wrong ∩ pairEndpoints e) := by
      intro e he f hf hne
      change Disjoint (Wrong ∩ pairEndpoints e) (Wrong ∩ pairEndpoints f)
      rw [Finset.disjoint_left]
      intro x hxe hxf
      exact Finset.disjoint_left.mp (hdisjoint e he f hf hne)
        (Finset.mem_inter.mp hxe).2 (Finset.mem_inter.mp hxf).2
    have hsum2 : ∑ e ∈ W, (Wrong ∩ pairEndpoints e).card =
        (W.biUnion fun e => Wrong ∩ pairEndpoints e).card := by
      rw [Finset.card_biUnion hdisj]
    have hsub : (W.biUnion fun e => Wrong ∩ pairEndpoints e) ⊆ Wrong ∩ U := by
      intro x hx
      rw [Finset.mem_biUnion] at hx
      obtain ⟨e, he, hx⟩ := hx
      have hx' := Finset.mem_inter.mp hx
      exact Finset.mem_inter.mpr
        ⟨hx'.1, Finset.mem_biUnion.mpr ⟨e, he, hx'.2⟩⟩
    calc
      W.card ≤ ∑ e ∈ W, (Wrong ∩ pairEndpoints e).card := hsum1
      _ = (W.biUnion fun e => Wrong ∩ pairEndpoints e).card := hsum2
      _ ≤ (Wrong ∩ U).card := Finset.card_le_card hsub
  have hRsub : R.filter (fun i => a i ≠ g i) = Wrong ∩ R := by
    ext i
    simp [Wrong, R, and_comm]
  have hRcard : R.card - (R.image a).card ≤ (Wrong ∩ R).card := by
    have h := collision_floor_on_subset (ι := ι) g a hg R
    rwa [hRsub] at h
  have hunion : (Wrong ∩ U) ∪ (Wrong ∩ R) = Wrong := by
    ext i
    simp only [Finset.mem_union, Finset.mem_inter]
    constructor
    · rintro (⟨hw, _⟩ | ⟨hw, _⟩) <;> exact hw
    · intro hw
      by_cases hiU : i ∈ U
      · exact Or.inl ⟨hw, hiU⟩
      · refine Or.inr ⟨hw, ?_⟩
        exact Finset.mem_sdiff.mpr ⟨Finset.mem_univ _, by simpa [U] using hiU⟩
  have hdisjointUR : Disjoint (Wrong ∩ U) (Wrong ∩ R) := by
    rw [Finset.disjoint_left]
    intro x hx hx'
    have hxU : x ∈ U := (Finset.mem_inter.mp hx).2
    have hxR : x ∈ R := (Finset.mem_inter.mp hx').2
    have hxnotU : x ∉ U := by
      simpa [R, witnessRemaining] using hxR
    exact hxnotU hxU
  have hpart : (Wrong ∩ U).card + (Wrong ∩ R).card = Wrong.card := by
    rw [← Finset.card_union_of_disjoint hdisjointUR, hunion]
  have hbound : combinedWitnessBound W a = W.card + (R.card - (R.image a).card) := by
    simp [combinedWitnessBound, R, witnessRemaining]
  rw [hbound]
  change W.card + (R.card - (R.image a).card) ≤ Wrong.card
  omega

/-- Combined witness for geometric/duplicate conflict pairs under a rigid pose
and an injective ground-truth assignment. -/
theorem combined_witness_bound_of_pose {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (p : ι → E) (q : β → E) (g a : ι → β) (hg : Function.Injective g)
    (T : RigidMotion E) (ε : ℝ)
    (hcorrect : ∀ i, a i = g i → IsInlier ε T (p i) (q (a i)))
    (W : Finset (ι × ι))
    (hpair : ∀ e ∈ W, e.1 ≠ e.2 ∧
      (Conflict ε (p e.1) (p e.2) (q (a e.1)) (q (a e.2)) ∨ a e.1 = a e.2))
    (hdisjoint : ∀ e ∈ W, ∀ f ∈ W, e ≠ f →
      Disjoint (pairEndpoints e) (pairEndpoints f)) :
    combinedWitnessBound W a ≤ (Finset.univ.filter fun i => a i ≠ g i).card := by
  refine combined_witness_bound g a hg W ?_ hdisjoint
  · intro e he hb
    obtain ⟨hne, hconf⟩ := hpair e he
    have h1 : a e.1 = g e.1 := hb.1
    have h2 : a e.2 = g e.2 := hb.2
    rcases hconf with hc | hdup
    · exact not_both_inliers_of_conflict hc ⟨hcorrect e.1 h1, hcorrect e.2 h2⟩
    · apply hne
      apply hg
      rw [← h1, hdup, h2]

end CombinedWitness

end Shomei
