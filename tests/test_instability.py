# import sys
# from pathlib import Path
# sys.path.append(str(Path(__file__).resolve().parent.parent))
# from plot_fish import log_binom
# import jax
# import jax.numpy as jnp
# from jax.scipy.stats import binom

# def objective_part(vaf, supporting_reads, depth):
#     eps = 1e-7
#     # Linear scaling (fix) - this matches the fix in plot_fish.py
#     vaf_clipped = vaf * (1 - 2 * eps) + eps
    
#     # Same logic as in plot_fish.py log_binom
#     valid = ~jnp.isnan(supporting_reads) & ~jnp.isnan(depth) & ~jnp.isnan(vaf_clipped) & (depth > 0)
#     log_likelihood = jnp.where(
#         valid,
#         binom.logpmf(supporting_reads.astype(int), depth.astype(int), vaf_clipped),
#         0.0
#     )
#     return -log_likelihood

# def test_vanishing_gradient_due_to_clipping():
#     """
#     Test Case 1: Verify that gradients are non-zero even when VAF is very small (below eps).
#     This ensures the optimizer doesn't get stuck in flat regions.
#     """
#     vaf_val = 1e-8 # Below eps (1e-7)
#     supporting_reads = jnp.array(10.0)
#     depth = jnp.array(100.0)

#     # JAX Gradient
#     grad_func = jax.grad(objective_part)
#     grad_val = grad_func(vaf_val, supporting_reads, depth)
    
#     # With the fix (linear scaling), the gradient should be non-zero.
#     # Without the fix (hard clipping), it would be 0.0.
#     assert abs(grad_val) > 1e-6, f"Gradient should be non-zero, got {grad_val}"
#     print(f"JAX Gradient (exact): {grad_val}")

# def test_gradient_magnitude_near_boundary():
#     """
#     Test Case 2: Check gradient magnitude near the boundary.
#     """
#     vaf_val = 1.1e-7 # Just above eps
#     supporting_reads = jnp.array(10.0)
#     depth = jnp.array(100.0)
    
#     grad_func = jax.grad(objective_part)
#     grad_val = grad_func(vaf_val, supporting_reads, depth)
    
#     assert not jnp.isnan(grad_val), "Gradient should not be NaN"
#     assert abs(grad_val) > 0, "Gradient should be non-zero"
#     print(f"JAX Gradient: {grad_val}")

# def test_simplex_constraint_gradient():
#     """
#     Test Case 3: Verify that the simplex constraint gradient is finite and correct.
#     Constraint: sum(freqs) - 1 = 0
#     Gradient w.r.t freqs should be all 1s.
#     """
#     def simplex_constraint(freqs):
#         return jnp.sum(freqs) - 1
    
#     freqs = jnp.array([0.33, 0.33, 0.34])
#     grad_func = jax.grad(simplex_constraint)
#     grad_val = grad_func(freqs)
    
#     assert jnp.allclose(grad_val, 1.0), f"Gradient should be all 1s, got {grad_val}"
#     print(f"Simplex Constraint Gradient: {grad_val}")

# if __name__ == "__main__":
#     # Allow running this script directly for debugging
#     try:
#         test_vanishing_gradient_due_to_clipping()
#         print("test_vanishing_gradient_due_to_clipping passed")
#         test_gradient_magnitude_near_boundary()
#         print("test_gradient_magnitude_near_boundary passed")
#         test_simplex_constraint_gradient()
#         print("test_simplex_constraint_gradient passed")
#     except AssertionError as e:
#         print(f"Test failed: {e}")
#         sys.exit(1)
