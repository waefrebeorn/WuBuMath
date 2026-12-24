/-
  MANIFOLD_PROOFS.lean — Verified manifold & nesting theorems for WuBuMath.
  Re-exports the 0-sorry proofs from `WubuProofs`.
-/
import WubuProofs.BallClosureND
import WubuProofs.WuBuNestingGift
import WubuProofs.PoincareBall
import WubuProofs.HyperbolicGyration

#check @mobiusAddND_ball_closure
#check @nest_transition_mem_ball
#check @nest_transition_conformal_factor
#check @nest_transition_rescaled_isometry
#check @nest_transition_same_curvature_isometry
#check @nesting_chain_scaled_isometry
#check @golden_nesting_chain_isometry
#check @golden_nesting_chain_desc_isometry
