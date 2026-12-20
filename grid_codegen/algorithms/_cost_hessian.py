"""Shared ordering for weighted cost Hessian products in emitted CUDA."""

# Compute both entries as (J_i * weight) * J_j with i >= j. Swapping
# operands can lose symmetry under cancellation. Only the reads use these
# indices, so each thread still adds to its own (possibly strided) entry.
GRAM_INDICES = "const int gram_i = row < col ? col : row, gram_j = row < col ? row : col;"
