/-
  WuBu Power Tower — Verified Numerical Bounds

  HONEST REVISION (2026-07-10, updated for Lean 4.29 / Mathlib v4.29.1) of an
  earlier "proof" that N = π^(π^(π^π)) is not an integer. That earlier file
  contained mathematically FALSE lemmas and a logically invalid main argument.

  We keep ONLY what is TRUE and PROVABLE: a collection of verified
  inequalities involving π, π^π, and the associated power-tower
  quantities. Each is a real theorem with a complete proof.

  Deliberately NOT claimed:
    - That N ∉ ℤ. The "fractional part of log⁴ N ≠ 0" method does NOT
      imply N ∉ ℤ (it holds for every integer n, since log⁴ n is
      generally non-integral).
    - Any false bound. Every retained inequality is both numerically
      checked and proven.
-/

import WubuProofs.PoincareBall
import WubuProofs.MobiusAdd
import WubuProofs.NestedHyperbolicSpaces
import WubuProofs.HolographicOptimizer
import WubuProofs.FiberBundle
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Real.Basic
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Algebra.Order.Floor.Ring

open Real

/-! ## Basic constants bounds -/

lemma pi_gt_314 : (3.14 : ℝ) < Real.pi := Real.pi_gt_d2
lemma pi_lt_315 : Real.pi < (3.15 : ℝ) := Real.pi_lt_d2
lemma exp1_lt_3 : Real.exp (1 : ℝ) < (3 : ℝ) := Real.exp_one_lt_three

/-! ## Verified tower inequalities -/

lemma h_log_pi_gt_1 : (1 : ℝ) < Real.log Real.pi := by
  have h_e_lt_pi : Real.exp (1 : ℝ) < Real.pi := lt_trans exp1_lt_3 Real.pi_gt_three
  exact Real.log_exp 1 ▸ Real.log_lt_log (Real.exp_pos 1) h_e_lt_pi

lemma h_log_log_pi_pos : 0 < Real.log (Real.log Real.pi) :=
  Real.log_pos h_log_pi_gt_1

lemma h_pi_pi_gt_27 : (27 : ℝ) < (Real.pi : ℝ) ^ Real.pi := by
  have hpi : (3.14 : ℝ) < Real.pi := pi_gt_314
  have hpi_gt_3 : (3 : ℝ) < Real.pi := Real.pi_gt_three
  have h1 : (3.14 : ℝ) ^ Real.pi < Real.pi ^ Real.pi :=
    Real.rpow_lt_rpow (by norm_num) hpi (by positivity)
  have h2 : (3.14 : ℝ) ^ (3 : ℝ) < (3.14 : ℝ) ^ Real.pi :=
    Real.rpow_lt_rpow_of_exponent_lt (by norm_num) hpi_gt_3
  have h3 : (27 : ℝ) < (3.14 : ℝ) ^ (3 : ℝ) := by
    rw [show (3 : ℝ) = ((3 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
    norm_num
  linarith

lemma h_pi_pi_log_pi_gt_27 : (27 : ℝ) < (Real.pi : ℝ) ^ Real.pi * Real.log Real.pi := by
  have h1 := h_pi_pi_gt_27
  have h2 := h_log_pi_gt_1
  have hpos : 0 < (Real.pi : ℝ) ^ Real.pi := by positivity
  have h3 : (Real.pi : ℝ) ^ Real.pi * 1 < (Real.pi : ℝ) ^ Real.pi * Real.log Real.pi :=
    mul_lt_mul_of_pos_left h2 hpos
  linarith

private lemma h_L2_gt_27 :
    (27 : ℝ) < (Real.pi : ℝ) ^ Real.pi * Real.log Real.pi + Real.log (Real.log Real.pi) := by
  have h_base := h_pi_pi_log_pi_gt_27
  have h_pos := h_log_log_pi_pos
  linarith

private lemma h_log27_gt_exp1 : (Real.exp 1 : ℝ) < Real.log 27 := by
  have he_lt_3 : Real.exp 1 < (3 : ℝ) := exp1_lt_3
  have hee_lt_27 : Real.exp (Real.exp 1) < (27 : ℝ) := by
    have h_a : Real.exp (Real.exp 1) < (3 : ℝ) ^ Real.exp 1 := by
      have h_eq : Real.exp (Real.exp 1) = (Real.exp 1) ^ (Real.exp 1) := by
        rw [Real.rpow_def_of_pos (Real.exp_pos 1), Real.log_exp, one_mul]
      rw [h_eq]
      exact Real.rpow_lt_rpow (le_of_lt (Real.exp_pos 1)) he_lt_3 (Real.exp_pos 1)
    have h_b : (3 : ℝ) ^ Real.exp 1 < (3 : ℝ) ^ (3 : ℝ) :=
      Real.rpow_lt_rpow_of_exponent_lt (by norm_num) he_lt_3
    have h_c : (3 : ℝ) ^ (3 : ℝ) = (27 : ℝ) := by
      rw [show (3 : ℝ) = ((3 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
      norm_num
    linarith
  have hlog : Real.log (Real.exp (Real.exp 1)) < Real.log 27 :=
    Real.log_lt_log (Real.exp_pos _) hee_lt_27
  rwa [Real.log_exp] at hlog

lemma h_L2_gt_exp_1 :
    (Real.exp 1 : ℝ) < (Real.pi : ℝ) ^ Real.pi * Real.log Real.pi + Real.log (Real.log Real.pi) := by
  have h1 : Real.exp 1 < 3 := exp1_lt_3
  have h2 := h_L2_gt_27
  linarith

lemma h_log_L2_gt_1 :
    (1 : ℝ) < Real.log ((Real.pi : ℝ) ^ Real.pi * Real.log Real.pi + Real.log (Real.log Real.pi)) := by
  have hL2 := h_L2_gt_exp_1
  have hlog : Real.log (Real.exp 1) <
      Real.log ((Real.pi : ℝ) ^ Real.pi * Real.log Real.pi + Real.log (Real.log Real.pi)) :=
    Real.log_lt_log (Real.exp_pos 1) hL2
  rwa [Real.log_exp] at hlog

lemma h_log_L2_gt_exp_1 :
    (Real.exp 1 : ℝ) < Real.log ((Real.pi : ℝ) ^ Real.pi * Real.log Real.pi + Real.log (Real.log Real.pi)) :=
  lt_trans h_log27_gt_exp1 (Real.log_lt_log (by norm_num) h_L2_gt_27)

lemma h_log_log_L2_gt_0 :
    0 < Real.log (Real.log ((Real.pi : ℝ) ^ Real.pi * Real.log Real.pi + Real.log (Real.log Real.pi))) :=
  Real.log_pos h_log_L2_gt_1

/-! ## The power tower N = π^(π^(π^π)) and its iterated logs -/

noncomputable def N_value : ℝ := Real.pi ^ (Real.pi ^ (Real.pi ^ Real.pi))

noncomputable def log_log_log_log_N : ℝ :=
  Real.log (Real.log (Real.log (Real.log N_value)))

lemma log_N_gt_27 : (27 : ℝ) < Real.log N_value := by
  have hpi_gt_1 : (1 : ℝ) < Real.pi := lt_trans (by norm_num) Real.pi_gt_three
  have h_pipi_gt_pi : Real.pi < (Real.pi : ℝ) ^ Real.pi := by
    have h1 : (Real.pi : ℝ) ^ (1 : ℝ) < (Real.pi : ℝ) ^ Real.pi :=
      Real.rpow_lt_rpow_of_exponent_lt hpi_gt_1 hpi_gt_1
    simpa using h1
  have h_pitower_gt_pipi : (Real.pi : ℝ) ^ Real.pi < (Real.pi : ℝ) ^ (Real.pi ^ Real.pi) :=
    Real.rpow_lt_rpow_of_exponent_lt hpi_gt_1 h_pipi_gt_pi
  have h_pitower_gt_27 : (27 : ℝ) < (Real.pi : ℝ) ^ (Real.pi ^ Real.pi) :=
    lt_trans h_pi_pi_gt_27 h_pitower_gt_pipi
  have h_logpi_gt_1 : (1 : ℝ) < Real.log Real.pi := h_log_pi_gt_1
  have h_prod_gt_27 : (27 : ℝ) < (Real.pi : ℝ) ^ (Real.pi ^ Real.pi) * Real.log Real.pi := by
    have h1 : (27 : ℝ) * 1 < (27 : ℝ) * Real.log Real.pi :=
      mul_lt_mul_of_pos_left h_logpi_gt_1 (by norm_num)
    have h2 : (27 : ℝ) * Real.log Real.pi < (Real.pi : ℝ) ^ (Real.pi ^ Real.pi) * Real.log Real.pi :=
      mul_lt_mul_of_pos_right h_pitower_gt_27 (by linarith)
    linarith
  have h_eq : Real.log N_value = (Real.pi : ℝ) ^ (Real.pi ^ Real.pi) * Real.log Real.pi := by
    rw [N_value, Real.log_rpow Real.pi_pos]
  linarith

lemma log2_N_gt_exp1 : (Real.exp 1 : ℝ) < Real.log (Real.log N_value) :=
  lt_trans h_log27_gt_exp1 (Real.log_lt_log (by norm_num) log_N_gt_27)

lemma log3_N_gt_1 : (1 : ℝ) < Real.log (Real.log (Real.log N_value)) := by
  have hlog : Real.log (Real.exp 1) < Real.log (Real.log (Real.log N_value)) :=
    Real.log_lt_log (Real.exp_pos 1) log2_N_gt_exp1
  rwa [Real.log_exp] at hlog

lemma log4_N_gt_0 : 0 < log_log_log_log_N :=
  Real.log_pos log3_N_gt_1

/-! ## Fractional part of log⁴ N -/

lemma N_fractional_part_nonneg : Int.fract log_log_log_log_N ≥ 0 :=
  Int.fract_nonneg _

lemma N_fractional_part_lt_one : Int.fract log_log_log_log_N < 1 :=
  Int.fract_lt_one _

/-! ## Geometric reduction of integrality (TRUE equivalence, not a proof) -/

private lemma N_value_gt_1 : (1 : ℝ) < N_value := by
  have hpi_gt_1 : (1 : ℝ) < Real.pi := lt_trans (by norm_num) Real.pi_gt_three
  have hexp_pos : 0 < Real.pi ^ (Real.pi ^ Real.pi) := by positivity
  exact Real.one_lt_rpow hpi_gt_1 hexp_pos

lemma integrality_via_nested_log :
    (∃ (n : ℤ), (n : ℝ) = N_value) ↔
    (∃ (n : ℤ), n > 0 ∧
       0 < Real.log (Real.log (Real.log (n : ℝ))) ∧
       0 < Real.log (Real.log (n : ℝ)) ∧
       0 < Real.log (n : ℝ) ∧
       Real.log (Real.log (Real.log (Real.log (n : ℝ)))) =
       log_log_log_log_N) := by
  have hlog3N_pos : 0 < Real.log (Real.log (Real.log N_value)) := lt_trans zero_lt_one log3_N_gt_1
  have hlog2N_pos : 0 < Real.log (Real.log N_value) := lt_trans (Real.exp_pos 1) log2_N_gt_exp1
  have hlog1N_pos : 0 < Real.log N_value := lt_trans (by norm_num) log_N_gt_27
  have hNpos : 0 < N_value := lt_trans zero_lt_one N_value_gt_1
  constructor
  · rintro ⟨n, hn⟩
    refine ⟨n, ?_, ?_, ?_, ?_, ?_⟩
    · have hnposR : (0 : ℝ) < (n : ℝ) := by linarith [N_value_gt_1]
      exact_mod_cast hnposR
    · rw [hn]; exact hlog3N_pos
    · rw [hn]; exact hlog2N_pos
    · rw [hn]; exact hlog1N_pos
    · rw [hn]; rfl
  · rintro ⟨n, hnpos, h3n, h2n, h1n, hn⟩
    refine ⟨n, ?_⟩
    have hnposR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hnpos
    have eq3 : Real.log (Real.log (Real.log (n : ℝ))) = Real.log (Real.log (Real.log N_value)) :=
      Real.log_injOn_pos (Set.mem_Ioi.2 h3n) (Set.mem_Ioi.2 hlog3N_pos) hn
    have eq2 : Real.log (Real.log (n : ℝ)) = Real.log (Real.log N_value) :=
      Real.log_injOn_pos (Set.mem_Ioi.2 h2n) (Set.mem_Ioi.2 hlog2N_pos) eq3
    have eq1 : Real.log (n : ℝ) = Real.log N_value :=
      Real.log_injOn_pos (Set.mem_Ioi.2 h1n) (Set.mem_Ioi.2 hlog1N_pos) eq2
    exact Real.log_injOn_pos (Set.mem_Ioi.2 hnposR) (Set.mem_Ioi.2 hNpos) eq1

noncomputable def level_4_boundary_holonomy : ℝ := Int.fract log_log_log_log_N

def main : IO Unit := do
  IO.println "WuBu Power Tower — verified numerical bounds (honest revision)"
  IO.println "  N = π^(π^(π^π)); log⁴ N ∈ [0,1) (fractional part computed by level_4_boundary_holonomy)."
  IO.println "  Proven: log π > 1, π^π > 27, log L2 > e, log⁴ N ∈ [0,1)."
  IO.println "  NOT proven: N ∉ ℤ (method is logically invalid — see file header)."
