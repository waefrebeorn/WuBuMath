/-
  WuBuNestingGift.lean — nesting statements that are actually proved.

  Scope, stated honestly:
  * Ball inclusion B(0, r₁) ⊆ B(0, r₂) for r₁ < r₂, in every dimension n
    (the repo's NestedHyperbolicSpaces.lean proves only n = 1).
  * A concrete NestingChain: levels with nonincreasing dimension, golden-ratio
    curvatures c_i = φ^(i-2), and scales s_i = φ^(-(i-2)/2), so that the
    product c_i · s_i² is the same at every level. This exhibits a chain
    satisfying the structure's two conditions. It is NOT a proof that one
    hyperbolic level embeds isometrically into another.
-/
import WubuProofs.NestedHyperbolicSpaces
import Mathlib.Tactic

open Real Set

/-- Nested balls in any dimension: if r₁ < r₂ then the open ball of radius r₁
    is contained in the open ball of radius r₂. -/
theorem nested_balls_nd (n : ℕ) (r₁ r₂ : ℝ) (h : r₁ < r₂) :
    euclidean_ball n r₁ ⊆ euclidean_ball n r₂ := by
  intro x hx
  simp only [euclidean_ball, Set.mem_setOf_eq] at hx ⊢
  exact lt_trans hx h

/-- Golden-ratio scale paired with the golden-ratio curvature so that
    c · s² = 1 at every level. -/
noncomputable def phi_scale (level : ℕ) : ℝ := φ ^ (-(((level : ℝ) - 2) / 2))

theorem phi_scale_pos (level : ℕ) : 0 < phi_scale level := by
  unfold phi_scale
  have hφ : 0 < φ := by unfold φ; positivity
  exact Real.rpow_pos_of_pos hφ _

theorem phi_curvature_mul_scale_sq (level : ℕ) :
    phi_curvature level * phi_scale level ^ 2 = 1 := by
  have hφ : 0 < φ := by unfold φ; positivity
  unfold phi_curvature phi_scale
  rw [← Real.rpow_natCast (φ ^ (-(((level : ℝ) - 2) / 2))) 2]
  rw [← Real.rpow_mul (le_of_lt hφ)]
  rw [← Real.rpow_add hφ]
  have hz : ((level : ℝ) - 2) + (-(((level : ℝ) - 2) / 2)) * ((2 : ℕ) : ℝ) = 0 := by
    push_cast
    ring
  rw [hz, Real.rpow_zero]

/-- One level of the golden nesting: dimension `d`, curvature φ^(i-2),
    scale φ^(-(i-2)/2). -/
noncomputable def golden_level (d : ℕ) (i : ℕ) : HyperbolicLevel where
  dim := d
  curvature := phi_curvature i
  scale := phi_scale i
  curvature_pos := phi_curvature_positive i
  scale_pos := phi_scale_pos i

/-- The constant-dimension golden levels form a NestingChain. -/
theorem golden_nesting_chain (d : ℕ) : NestingChain (golden_level d) where
  dim_decreasing := by
    intro i
    simp [golden_level]
  metric_preserved := by
    intro i
    simp only [golden_level]
    rw [phi_curvature_mul_scale_sq i, phi_curvature_mul_scale_sq (i + 1)]

/-- Shrinking dimensions: level i has dimension (D - i) truncated at 0 is not
    needed; use dimension D + (K - i) for i ≤ K, encoded as D + (K - i). -/
noncomputable def golden_level_desc (D K : ℕ) (i : ℕ) : HyperbolicLevel where
  dim := D + (K - i)
  curvature := phi_curvature i
  scale := phi_scale i
  curvature_pos := phi_curvature_positive i
  scale_pos := phi_scale_pos i

theorem golden_nesting_chain_desc (D K : ℕ) : NestingChain (golden_level_desc D K) where
  dim_decreasing := by
    intro i
    simp only [golden_level_desc]
    exact Nat.add_le_add_left (Nat.sub_le_sub_left (Nat.le_succ i) K) D
  metric_preserved := by
    intro i
    simp only [golden_level_desc]
    rw [phi_curvature_mul_scale_sq i, phi_curvature_mul_scale_sq (i + 1)]


#print axioms nested_balls_nd
#print axioms phi_scale_pos
#print axioms phi_curvature_mul_scale_sq
#print axioms golden_nesting_chain
#print axioms golden_nesting_chain_desc
