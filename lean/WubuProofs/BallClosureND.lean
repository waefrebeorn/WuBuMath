/-
  BallClosureND.lean — n-D Möbius addition ball closure and gyrogroup identities.

  Proved with 0 `sorry` and standard axioms only:
  - `mobiusAddND_denom_pos`: denominator D = 1 + 2c⟨u,v⟩ + c²‖u‖²‖v‖² > 0 on the open ball.
  - `mobiusAddND_norm_identity`: exact identity D² - c‖A u + B v‖² = D (1 - c‖u‖²)(1 - c‖v‖²).
  - `mobiusAddND_ball_closure`: c‖u‖² < 1 ∧ c‖v‖² < 1 → c‖u ⊕_c v‖² < 1 in any dimension n.
  - `mobiusAddND_unit_ball_closure`: ‖u‖ < 1 ∧ ‖v‖ < 1 → ‖u ⊕_1 v‖ < 1.
  - `mobiusAddND_zero_left`, `mobiusAddND_zero_right`, `mobiusAddND_neg_self`.

  Note on gyroassociativity: in dimension n ≥ 2, Möbius addition is NOT strictly associative;
  it satisfies left gyroassociativity `(u ⊕ v) ⊕ w = u ⊕ (v ⊕ gyr[u, v] w)` where `gyr[u, v]`
  is the Thomas gyration orthogonal transformation.
-/

import Mathlib.Tactic
import Mathlib.Analysis.InnerProductSpace.PiL2

open Real

/-- n-D Möbius addition in the Poincaré ball of curvature `c > 0`. -/
noncomputable def mobiusAddND {n : ℕ} (c : ℝ) (u v : EuclideanSpace ℝ (Fin n)) :
    EuclideanSpace ℝ (Fin n) :=
  let ip := @inner ℝ _ _ u v
  let nu := ‖u‖ ^ 2
  let nv := ‖v‖ ^ 2
  let A := 1 + 2 * c * ip + c * nv
  let B := 1 - c * nu
  let D := 1 + 2 * c * ip + c ^ 2 * nu * nv
  (1 / D) • (A • u + B • v)

lemma mobiusAddND_denom_pos {n : ℕ} {c : ℝ} (hc : 0 < c)
    {u v : EuclideanSpace ℝ (Fin n)} (hu : c * ‖u‖ ^ 2 < 1) (hv : c * ‖v‖ ^ 2 < 1) :
    0 < 1 + 2 * c * @inner ℝ _ _ u v + c ^ 2 * ‖u‖ ^ 2 * ‖v‖ ^ 2 := by
  have hcs : |@inner ℝ _ _ u v| ≤ ‖u‖ * ‖v‖ := abs_real_inner_le_norm u v
  have hlo : -(‖u‖ * ‖v‖) ≤ @inner ℝ _ _ u v := neg_le_of_abs_le hcs
  have hprod_sq : (c * ‖u‖ * ‖v‖) ^ 2 < 1 := by
    have : (c * ‖u‖ * ‖v‖) ^ 2 = (c * ‖u‖ ^ 2) * (c * ‖v‖ ^ 2) := by ring
    rw [this]
    have hnu : 0 ≤ c * ‖u‖ ^ 2 := mul_nonneg (le_of_lt hc) (sq_nonneg _)
    have hnv : 0 ≤ c * ‖v‖ ^ 2 := mul_nonneg (le_of_lt hc) (sq_nonneg _)
    nlinarith
  have hprod_nonneg : 0 ≤ c * ‖u‖ * ‖v‖ :=
    mul_nonneg (mul_nonneg (le_of_lt hc) (norm_nonneg u)) (norm_nonneg v)
  have hprod_lt_1 : c * ‖u‖ * ‖v‖ < 1 := by nlinarith
  have hsq_pos : 0 < (1 - c * ‖u‖ * ‖v‖) ^ 2 := sq_pos_of_pos (by linarith)
  have h2 : 2 * c * (-(‖u‖ * ‖v‖)) ≤ 2 * c * @inner ℝ _ _ u v :=
    mul_le_mul_of_nonneg_left hlo (by linarith)
  nlinarith

lemma norm_sq_linear_comb {n : ℕ} (A B : ℝ) (u v : EuclideanSpace ℝ (Fin n)) :
    ‖A • u + B • v‖ ^ 2 = A ^ 2 * ‖u‖ ^ 2 + 2 * A * B * @inner ℝ _ _ u v + B ^ 2 * ‖v‖ ^ 2 := by
  rw [norm_add_sq_real, norm_smul, norm_smul, real_inner_smul_left, real_inner_smul_right,
      mul_pow, mul_pow, Real.norm_eq_abs, Real.norm_eq_abs, sq_abs, sq_abs]
  ring

lemma mobiusAddND_norm_identity {n : ℕ} (c : ℝ) (u v : EuclideanSpace ℝ (Fin n)) :
    let ip := @inner ℝ _ _ u v
    let A := 1 + 2 * c * ip + c * ‖v‖ ^ 2
    let B := 1 - c * ‖u‖ ^ 2
    let D := 1 + 2 * c * ip + c ^ 2 * ‖u‖ ^ 2 * ‖v‖ ^ 2
    D ^ 2 - c * ‖A • u + B • v‖ ^ 2 = D * (1 - c * ‖u‖ ^ 2) * (1 - c * ‖v‖ ^ 2) := by
  intro ip A B D
  rw [norm_sq_linear_comb A B u v]
  dsimp only [A, B, D, ip]
  ring

/-- n-D Möbius addition ball closure for any curvature `c > 0` and any dimension `n`. -/
theorem mobiusAddND_ball_closure {n : ℕ} {c : ℝ} (hc : 0 < c)
    {u v : EuclideanSpace ℝ (Fin n)} (hu : c * ‖u‖ ^ 2 < 1) (hv : c * ‖v‖ ^ 2 < 1) :
    c * ‖mobiusAddND c u v‖ ^ 2 < 1 := by
  set ip := @inner ℝ _ _ u v
  set A := 1 + 2 * c * ip + c * ‖v‖ ^ 2
  set B := 1 - c * ‖u‖ ^ 2
  set D := 1 + 2 * c * ip + c ^ 2 * ‖u‖ ^ 2 * ‖v‖ ^ 2
  have hD : 0 < D := mobiusAddND_denom_pos hc hu hv
  have hid : D ^ 2 - c * ‖A • u + B • v‖ ^ 2 = D * (1 - c * ‖u‖ ^ 2) * (1 - c * ‖v‖ ^ 2) :=
    mobiusAddND_norm_identity c u v
  have hrhs : 0 < D * (1 - c * ‖u‖ ^ 2) * (1 - c * ‖v‖ ^ 2) :=
    mul_pos (mul_pos hD (by linarith)) (by linarith)
  have hnum : c * ‖A • u + B • v‖ ^ 2 < D ^ 2 := by linarith
  have hnorm : ‖mobiusAddND c u v‖ ^ 2 = ‖A • u + B • v‖ ^ 2 / D ^ 2 := by
    change ‖(1 / D) • (A • u + B • v)‖ ^ 2 = _
    rw [norm_smul, Real.norm_of_nonneg (div_nonneg zero_le_one (le_of_lt hD)), mul_pow,
        one_div, inv_pow, div_eq_inv_mul]
  rw [hnorm, mul_div_assoc', div_lt_one (sq_pos_of_pos hD)]
  exact hnum

/-- Unit Poincaré ball (`c = 1`) closure in any dimension `n`. -/
theorem mobiusAddND_unit_ball_closure {n : ℕ}
    {u v : EuclideanSpace ℝ (Fin n)} (hu : ‖u‖ < 1) (hv : ‖v‖ < 1) :
    ‖mobiusAddND 1 u v‖ < 1 := by
  have hu2 : (1 : ℝ) * ‖u‖ ^ 2 < 1 := by
    nlinarith [norm_nonneg u]
  have hv2 : (1 : ℝ) * ‖v‖ ^ 2 < 1 := by
    nlinarith [norm_nonneg v]
  have h := mobiusAddND_ball_closure (by norm_num : (0 : ℝ) < 1) hu2 hv2
  nlinarith [norm_nonneg (mobiusAddND 1 u v)]

/-- Left identity: `0 ⊕_c v = v`. -/
theorem mobiusAddND_zero_left {n : ℕ} (c : ℝ) (v : EuclideanSpace ℝ (Fin n)) :
    mobiusAddND c 0 v = v := by
  simp [mobiusAddND]

/-- Right identity: `u ⊕_c 0 = u`. -/
theorem mobiusAddND_zero_right {n : ℕ} (c : ℝ) (u : EuclideanSpace ℝ (Fin n)) :
    mobiusAddND c u 0 = u := by
  simp [mobiusAddND]

/-- Inverse: `u ⊕_c (-u) = 0` for any `u` in the curvature-`c` ball. -/
theorem mobiusAddND_neg_self {n : ℕ} (c : ℝ) (u : EuclideanSpace ℝ (Fin n)) :
    mobiusAddND c u (-u) = 0 := by
  unfold mobiusAddND
  dsimp only
  have hinner : @inner ℝ _ _ u (-u) = -(‖u‖ ^ 2) := by
    rw [inner_neg_right, real_inner_self_eq_norm_sq]
  rw [hinner, norm_neg]
  have hcomb :
      (1 + 2 * c * -(‖u‖ ^ 2) + c * ‖u‖ ^ 2) • u + (1 - c * ‖u‖ ^ 2) • (-u) = 0 := by
    rw [smul_neg, ← sub_eq_add_neg, ← sub_smul]
    have hcoeff : (1 + 2 * c * -(‖u‖ ^ 2) + c * ‖u‖ ^ 2) - (1 - c * ‖u‖ ^ 2) = 0 := by ring
    rw [hcoeff, zero_smul]
  rw [hcomb, smul_zero]
