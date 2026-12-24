/-
  WuBuNestingGift.lean — Formal Lean 4 verification of WuBu Nesting.

  Proved with 0 `sorry` and standard axioms only:
  1. `nested_balls_nd`: Euclidean open ball inclusion B(0, r₁) ⊆ B(0, r₂) in any dimension n.
  2. `golden_nesting_chain` & `golden_nesting_chain_desc`: concrete `NestingChain` instances
     with curvatures c_i = φ^(i-2) and scales s_i = φ^(-(i-2)/2) satisfying c_i · s_i² = 1.
  3. Poincaré ball of curvature c > 0 in dimension n (`in_poincare_ball`), conformal factor
     `conformal_factor_c`, hyperbolic invariant `poincare_delta`, and hyperbolic distance
     `poincare_dist`.
  4. Inter-level transition map `nest_transition h c₁ c₂ R x = R (√(c₁/c₂) • pad_embed h x)`
     (zero-padding from d₁ ≤ d₂, curvature rescaling, and any orthogonal rotation R ∈ O(d₂)):
     - `nest_transition_mem_ball`: maps the curvature-c₁ ball strictly into the curvature-c₂ ball.
     - `nest_transition_conformal_factor`: preserves the conformal factor identically.
     - `nest_transition_rescaled_isometry`: √c₂ · d_{c₂}(R(T x), R(T y)) = √c₁ · d_{c₁}(x, y).
     - `nest_transition_same_curvature_isometry`: exact isometry d_c(R(T x), R(T y)) = d_c(x, y)
       when c₁ = c₂.
     - `nesting_chain_scaled_isometry`: across any `NestingChain`, the scale-normalized
       hyperbolic distance (1 / s_i) · d_{c_i} is preserved identically between every pair of
       levels (instantiated for `golden_nesting_chain` and `golden_nesting_chain_desc`).
-/

import WubuProofs.NestedHyperbolicSpaces
import Mathlib.Tactic

open Real Set

/-! ## Part 1: n-D Euclidean ball inclusion and golden-ratio NestingChain -/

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

/-- Shrinking dimensions: level i has dimension D + (K - i). -/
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

/-! ## Part 2: Poincaré ball of curvature c > 0 and hyperbolic isometric nesting -/

/-- Open Poincaré ball of curvature c > 0 in dimension n: `c * ‖x‖² < 1`. -/
def in_poincare_ball (n : ℕ) (c : ℝ) (x : EuclideanSpace ℝ (Fin n)) : Prop :=
  c * ‖x‖ ^ 2 < 1

/-- Conformal factor `λ_c(x) = 2 / (1 - c * ‖x‖²)`. -/
noncomputable def conformal_factor_c (n : ℕ) (c : ℝ) (x : EuclideanSpace ℝ (Fin n)) : ℝ :=
  2 / (1 - c * ‖x‖ ^ 2)

/-- Hyperbolic distance invariant `δ_c(x, y) = 2 c ‖x - y‖² / ((1 - c ‖x‖²)(1 - c ‖y‖²))`. -/
noncomputable def poincare_delta (n : ℕ) (c : ℝ) (x y : EuclideanSpace ℝ (Fin n)) : ℝ :=
  2 * c * ‖x - y‖ ^ 2 / ((1 - c * ‖x‖ ^ 2) * (1 - c * ‖y‖ ^ 2))

/-- Inverse hyperbolic cosine `arcosh(t) = log(t + √(t² - 1))` for `t ≥ 1`. -/
noncomputable def arcosh (t : ℝ) : ℝ :=
  Real.log (t + Real.sqrt (t ^ 2 - 1))

/-- Poincaré ball hyperbolic distance of curvature c > 0. -/
noncomputable def poincare_dist (n : ℕ) (c : ℝ) (x y : EuclideanSpace ℝ (Fin n)) : ℝ :=
  (1 / Real.sqrt c) * arcosh (1 + poincare_delta n c x y)

/-- Zero-padding coordinate embedding from `ℝ^{d₁}` into `ℝ^{d₂}` for `d₁ ≤ d₂`. -/
def pad_embed {d₁ d₂ : ℕ} (_h : d₁ ≤ d₂) (x : EuclideanSpace ℝ (Fin d₁)) :
    EuclideanSpace ℝ (Fin d₂) :=
  WithLp.toLp 2 fun i => if hi : i.val < d₁ then x.ofLp ⟨i.val, hi⟩ else 0

lemma pad_embed_sub {d₁ d₂ : ℕ} (h : d₁ ≤ d₂) (x y : EuclideanSpace ℝ (Fin d₁)) :
    pad_embed h (x - y) = pad_embed h x - pad_embed h y := by
  ext i
  change (if hi : i.val < d₁ then (x - y).ofLp ⟨i.val, hi⟩ else 0) =
         (if hi : i.val < d₁ then x.ofLp ⟨i.val, hi⟩ else 0) -
         (if hi : i.val < d₁ then y.ofLp ⟨i.val, hi⟩ else 0)
  split_ifs
  · rfl
  · ring

lemma norm_sq_pad_embed {d₁ d₂ : ℕ} (h : d₁ ≤ d₂) (x : EuclideanSpace ℝ (Fin d₁)) :
    ‖pad_embed h x‖ ^ 2 = ‖x‖ ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq]
  have hsub :
      ∑ i : Fin d₂, ‖(pad_embed h x).ofLp i‖ ^ 2 =
      ∑ i ∈ Finset.univ.image (Fin.castLE h), ‖(pad_embed h x).ofLp i‖ ^ 2 := by
    symm
    refine Finset.sum_subset (Finset.subset_univ _) fun i _ hi => ?_
    have hnotlt : ¬ i.val < d₁ := by
      intro hlt
      apply hi
      refine Finset.mem_image.mpr ⟨⟨i.val, hlt⟩, Finset.mem_univ _, ?_⟩
      ext; rfl
    change ‖(if hlt : i.val < d₁ then x.ofLp ⟨i.val, hlt⟩ else 0)‖ ^ 2 = 0
    simp [hnotlt]
  rw [hsub, Finset.sum_image (fun a _ b _ hab => Fin.castLE_injective h hab)]
  refine Finset.sum_congr rfl fun j _ => ?_
  change ‖(if hlt : (Fin.castLE h j).val < d₁ then x.ofLp ⟨(Fin.castLE h j).val, hlt⟩ else 0)‖ ^ 2 =
         ‖x.ofLp j‖ ^ 2
  simp [j.isLt]

lemma norm_pad_embed {d₁ d₂ : ℕ} (h : d₁ ≤ d₂) (x : EuclideanSpace ℝ (Fin d₁)) :
    ‖pad_embed h x‖ = ‖x‖ := by
  have hsq := norm_sq_pad_embed h x
  nlinarith [norm_nonneg (pad_embed h x), norm_nonneg x]

/-- Inter-level WuBu Nesting transition map: zero-pad from `d₁ ≤ d₂`, rescale by
    `√(c₁ / c₂)`, and apply any orthogonal rotation / linear isometry `R`. -/
noncomputable def nest_transition {d₁ d₂ : ℕ} (h : d₁ ≤ d₂) (c₁ c₂ : ℝ)
    (R : EuclideanSpace ℝ (Fin d₂) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d₂))
    (x : EuclideanSpace ℝ (Fin d₁)) : EuclideanSpace ℝ (Fin d₂) :=
  R ((Real.sqrt (c₁ / c₂)) • pad_embed h x)

lemma c_mul_norm_sq_nest_transition {d₁ d₂ : ℕ} (h : d₁ ≤ d₂) {c₁ c₂ : ℝ}
    (hc₁ : 0 < c₁) (hc₂ : 0 < c₂)
    (R : EuclideanSpace ℝ (Fin d₂) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d₂))
    (x : EuclideanSpace ℝ (Fin d₁)) :
    c₂ * ‖nest_transition h c₁ c₂ R x‖ ^ 2 = c₁ * ‖x‖ ^ 2 := by
  unfold nest_transition
  rw [R.norm_map, norm_smul, Real.norm_of_nonneg (Real.sqrt_nonneg _), mul_pow,
      Real.sq_sqrt (div_nonneg (le_of_lt hc₁) (le_of_lt hc₂)), norm_sq_pad_embed h]
  field_simp [ne_of_gt hc₂]

lemma c_mul_norm_sq_sub_nest_transition {d₁ d₂ : ℕ} (h : d₁ ≤ d₂) {c₁ c₂ : ℝ}
    (hc₁ : 0 < c₁) (hc₂ : 0 < c₂)
    (R : EuclideanSpace ℝ (Fin d₂) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d₂))
    (x y : EuclideanSpace ℝ (Fin d₁)) :
    c₂ * ‖nest_transition h c₁ c₂ R x - nest_transition h c₁ c₂ R y‖ ^ 2 =
    c₁ * ‖x - y‖ ^ 2 := by
  have hsub :
      nest_transition h c₁ c₂ R x - nest_transition h c₁ c₂ R y =
      nest_transition h c₁ c₂ R (x - y) := by
    unfold nest_transition
    rw [← map_sub, ← smul_sub, ← pad_embed_sub]
  rw [hsub]
  exact c_mul_norm_sq_nest_transition h hc₁ hc₂ R (x - y)

/-- (a) Ball-to-ball map: `nest_transition` maps the curvature-`c₁` Poincaré ball
    strictly into the curvature-`c₂` Poincaré ball. -/
theorem nest_transition_mem_ball {d₁ d₂ : ℕ} (h : d₁ ≤ d₂) {c₁ c₂ : ℝ}
    (hc₁ : 0 < c₁) (hc₂ : 0 < c₂)
    (R : EuclideanSpace ℝ (Fin d₂) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d₂))
    {x : EuclideanSpace ℝ (Fin d₁)} (hx : in_poincare_ball d₁ c₁ x) :
    in_poincare_ball d₂ c₂ (nest_transition h c₁ c₂ R x) := by
  unfold in_poincare_ball at hx ⊢
  rw [c_mul_norm_sq_nest_transition h hc₁ hc₂ R x]
  exact hx

/-- (b) Conformal factor invariance under `nest_transition`. -/
theorem nest_transition_conformal_factor {d₁ d₂ : ℕ} (h : d₁ ≤ d₂) {c₁ c₂ : ℝ}
    (hc₁ : 0 < c₁) (hc₂ : 0 < c₂)
    (R : EuclideanSpace ℝ (Fin d₂) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d₂))
    (x : EuclideanSpace ℝ (Fin d₁)) :
    conformal_factor_c d₂ c₂ (nest_transition h c₁ c₂ R x) = conformal_factor_c d₁ c₁ x := by
  unfold conformal_factor_c
  rw [c_mul_norm_sq_nest_transition h hc₁ hc₂ R x]

/-- Hyperbolic delta invariant is preserved identically under `nest_transition`. -/
theorem nest_transition_delta {d₁ d₂ : ℕ} (h : d₁ ≤ d₂) {c₁ c₂ : ℝ}
    (hc₁ : 0 < c₁) (hc₂ : 0 < c₂)
    (R : EuclideanSpace ℝ (Fin d₂) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d₂))
    (x y : EuclideanSpace ℝ (Fin d₁)) :
    poincare_delta d₂ c₂ (nest_transition h c₁ c₂ R x) (nest_transition h c₁ c₂ R y) =
    poincare_delta d₁ c₁ x y := by
  unfold poincare_delta
  rw [c_mul_norm_sq_nest_transition h hc₁ hc₂ R x,
      c_mul_norm_sq_nest_transition h hc₁ hc₂ R y]
  have hnum := c_mul_norm_sq_sub_nest_transition h hc₁ hc₂ R x y
  have h2 :
      2 * c₂ * ‖nest_transition h c₁ c₂ R x - nest_transition h c₁ c₂ R y‖ ^ 2 =
      2 * c₁ * ‖x - y‖ ^ 2 := by
    linarith
  rw [h2]

/-- (c) Exact rescaled hyperbolic isometry for any pair of positive curvatures:
    `√c₂ · d_{c₂}(R(T x), R(T y)) = √c₁ · d_{c₁}(x, y)`. -/
theorem nest_transition_rescaled_isometry {d₁ d₂ : ℕ} (h : d₁ ≤ d₂) {c₁ c₂ : ℝ}
    (hc₁ : 0 < c₁) (hc₂ : 0 < c₂)
    (R : EuclideanSpace ℝ (Fin d₂) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d₂))
    (x y : EuclideanSpace ℝ (Fin d₁)) :
    Real.sqrt c₂ * poincare_dist d₂ c₂ (nest_transition h c₁ c₂ R x) (nest_transition h c₁ c₂ R y) =
    Real.sqrt c₁ * poincare_dist d₁ c₁ x y := by
  unfold poincare_dist
  rw [nest_transition_delta h hc₁ hc₂ R x y]
  have hs₁ : Real.sqrt c₁ ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hc₁)
  have hs₂ : Real.sqrt c₂ ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hc₂)
  field_simp [hs₁, hs₂]

/-- (d) Exact same-curvature hyperbolic isometric embedding (`c₁ = c₂`, `d₁ ≤ d₂`). -/
theorem nest_transition_same_curvature_isometry {d₁ d₂ : ℕ} (h : d₁ ≤ d₂) {c : ℝ}
    (hc : 0 < c)
    (R : EuclideanSpace ℝ (Fin d₂) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d₂))
    (x y : EuclideanSpace ℝ (Fin d₁)) :
    poincare_dist d₂ c (nest_transition h c c R x) (nest_transition h c c R y) =
    poincare_dist d₁ c x y := by
  have hres := nest_transition_rescaled_isometry h hc hc R x y
  exact mul_left_cancel₀ (ne_of_gt (Real.sqrt_pos.mpr hc)) hres

/-! ## Part 3: Scale-normalized hyperbolic isometry across any NestingChain -/

lemma nesting_chain_metric_const (levels : ℕ → HyperbolicLevel) (hchain : NestingChain levels) :
    ∀ k : ℕ, (levels k).curvature * (levels k).scale ^ 2 =
             (levels 0).curvature * (levels 0).scale ^ 2 := by
  intro k
  induction k with
  | zero => rfl
  | succ k ih => rw [← hchain.metric_preserved k, ih]

lemma nesting_chain_metric_eq (levels : ℕ → HyperbolicLevel) (hchain : NestingChain levels)
    (i j : ℕ) :
    (levels i).curvature * (levels i).scale ^ 2 =
    (levels j).curvature * (levels j).scale ^ 2 := by
  rw [nesting_chain_metric_const levels hchain i, nesting_chain_metric_const levels hchain j]

lemma nesting_chain_scale_sqrt_eq (levels : ℕ → HyperbolicLevel) (hchain : NestingChain levels)
    (i j : ℕ) :
    (levels i).scale * Real.sqrt (levels i).curvature =
    (levels j).scale * Real.sqrt (levels j).curvature := by
  have hsq :
      ((levels i).scale * Real.sqrt (levels i).curvature) ^ 2 =
      ((levels j).scale * Real.sqrt (levels j).curvature) ^ 2 := by
    rw [mul_pow, mul_pow,
        Real.sq_sqrt (le_of_lt (levels i).curvature_pos),
        Real.sq_sqrt (le_of_lt (levels j).curvature_pos)]
    linarith [nesting_chain_metric_eq levels hchain i j]
  have hpos_i : 0 ≤ (levels i).scale * Real.sqrt (levels i).curvature :=
    mul_nonneg (le_of_lt (levels i).scale_pos) (Real.sqrt_nonneg _)
  have hpos_j : 0 ≤ (levels j).scale * Real.sqrt (levels j).curvature :=
    mul_nonneg (le_of_lt (levels j).scale_pos) (Real.sqrt_nonneg _)
  nlinarith

/-- Across ANY `NestingChain`, the scale-normalized hyperbolic distance `(1 / s_i) * d_{c_i}`
    is preserved identically under `nest_transition` between any levels `i, j` with
    `(levels i).dim ≤ (levels j).dim`. -/
theorem nesting_chain_scaled_isometry (levels : ℕ → HyperbolicLevel) (hchain : NestingChain levels)
    (i j : ℕ) (hdim : (levels i).dim ≤ (levels j).dim)
    (R : EuclideanSpace ℝ (Fin (levels j).dim) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin (levels j).dim))
    (x y : EuclideanSpace ℝ (Fin (levels i).dim)) :
    (1 / (levels j).scale) *
      poincare_dist (levels j).dim (levels j).curvature
        (nest_transition hdim (levels i).curvature (levels j).curvature R x)
        (nest_transition hdim (levels i).curvature (levels j).curvature R y) =
    (1 / (levels i).scale) *
      poincare_dist (levels i).dim (levels i).curvature x y := by
  have hres := nest_transition_rescaled_isometry hdim
    (levels i).curvature_pos (levels j).curvature_pos R x y
  have hss := nesting_chain_scale_sqrt_eq levels hchain i j
  have hsi : (levels i).scale ≠ 0 := ne_of_gt (levels i).scale_pos
  have hsj : (levels j).scale ≠ 0 := ne_of_gt (levels j).scale_pos
  have hci : Real.sqrt (levels i).curvature ≠ 0 :=
    ne_of_gt (Real.sqrt_pos.mpr (levels i).curvature_pos)
  have hcj : Real.sqrt (levels j).curvature ≠ 0 :=
    ne_of_gt (Real.sqrt_pos.mpr (levels j).curvature_pos)
  have hmul :
      (levels i).scale * Real.sqrt (levels i).curvature *
        ((1 / (levels j).scale) *
          poincare_dist (levels j).dim (levels j).curvature
            (nest_transition hdim (levels i).curvature (levels j).curvature R x)
            (nest_transition hdim (levels i).curvature (levels j).curvature R y)) =
      (levels i).scale * Real.sqrt (levels i).curvature *
        ((1 / (levels i).scale) *
          poincare_dist (levels i).dim (levels i).curvature x y) := by
    calc
      (levels i).scale * Real.sqrt (levels i).curvature *
          ((1 / (levels j).scale) *
            poincare_dist (levels j).dim (levels j).curvature
              (nest_transition hdim (levels i).curvature (levels j).curvature R x)
              (nest_transition hdim (levels i).curvature (levels j).curvature R y))
          = (levels j).scale * Real.sqrt (levels j).curvature *
            ((1 / (levels j).scale) *
              poincare_dist (levels j).dim (levels j).curvature
                (nest_transition hdim (levels i).curvature (levels j).curvature R x)
                (nest_transition hdim (levels i).curvature (levels j).curvature R y)) := by
            rw [hss]
      _ = Real.sqrt (levels j).curvature *
            poincare_dist (levels j).dim (levels j).curvature
              (nest_transition hdim (levels i).curvature (levels j).curvature R x)
              (nest_transition hdim (levels i).curvature (levels j).curvature R y) := by
            field_simp [hsj]
      _ = Real.sqrt (levels i).curvature *
            poincare_dist (levels i).dim (levels i).curvature x y := hres
      _ = (levels i).scale * Real.sqrt (levels i).curvature *
            ((1 / (levels i).scale) *
              poincare_dist (levels i).dim (levels i).curvature x y) := by
            field_simp [hsi]
  exact mul_left_cancel₀ (mul_ne_zero hsi hci) hmul

/-- Corollary for `golden_nesting_chain`: scale-normalized hyperbolic distance is preserved
    across all levels of the golden-ratio progression. -/
theorem golden_nesting_chain_isometry (d i j : ℕ)
    (R : EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d))
    (x y : EuclideanSpace ℝ (Fin d)) :
    (1 / phi_scale j) *
      poincare_dist d (phi_curvature j)
        (nest_transition (le_refl d) (phi_curvature i) (phi_curvature j) R x)
        (nest_transition (le_refl d) (phi_curvature i) (phi_curvature j) R y) =
    (1 / phi_scale i) * poincare_dist d (phi_curvature i) x y :=
  nesting_chain_scaled_isometry (golden_level d) (golden_nesting_chain d) i j (le_refl d) R x y

/-- Corollary for `golden_nesting_chain_desc`: lifting from a deeper (smaller-dim) shell `i`
    to a shallower (larger-dim) shell `j ≤ i` preserves scale-normalized hyperbolic distance. -/
theorem golden_nesting_chain_desc_isometry (D K i j : ℕ) (hij : j ≤ i)
    (R : EuclideanSpace ℝ (Fin (D + (K - j))) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin (D + (K - j))))
    (x y : EuclideanSpace ℝ (Fin (D + (K - i)))) :
    (1 / phi_scale j) *
      poincare_dist (D + (K - j)) (phi_curvature j)
        (nest_transition (Nat.add_le_add_left (Nat.sub_le_sub_left hij K) D)
          (phi_curvature i) (phi_curvature j) R x)
        (nest_transition (Nat.add_le_add_left (Nat.sub_le_sub_left hij K) D)
          (phi_curvature i) (phi_curvature j) R y) =
    (1 / phi_scale i) * poincare_dist (D + (K - i)) (phi_curvature i) x y :=
  nesting_chain_scaled_isometry (golden_level_desc D K) (golden_nesting_chain_desc D K) i j
    (Nat.add_le_add_left (Nat.sub_le_sub_left hij K) D) R x y
