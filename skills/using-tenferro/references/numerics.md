# Tensor layout and numerical tests

## Expose incorrect axes with a small example

Write down the indexed expression before translating it to `dot_general`. Mark paired batch axes, paired contraction axes and remaining free axes separately. Check the actual output axis order. Swapping operands may reorder free axes. Verify which side, if any, is conjugated.

For a column-major real matrix A with shape [2, 3], use this fixture.

```text
A = [[1, 2, 3],
     [4, 5, 6]]
flat storage = [1, 4, 2, 5, 3, 6]
x = [2, -1]
y[j] = sum_i A[i,j] * x[i]
expected shape = [3]
expected values = [-2, -1, 0]
```

Both inputs contract axis 0 with no batch axes. For this particular real product, reversing the operands gives the same vector. Do not generalize that equivalence to arbitrary contractions. A constructor such as `TypedTensorView::from_col_major` expects data already in the declared order. Relabeling row-major storage changes which element each index reads.

- To expose confusion between batches and free axes, give each batch distinct entries. Include a noncontiguous slice if supported. A slice may retain its parent's column stride.
- To distinguish transpose from complex adjoint, use a nonzero imaginary component. For a one-element input A = [1 + 2i] and x = [1], the two answers are 1 + 2i and 1 − 2i.
- To detect conjugation on the wrong operand, use x = [1, i]ᵀ and K = [[0, 1], [0, 0]]. Then xᵀ K conj(x) = −i and xᴴ K x = +i. A real input or diagonal K can hide the error. If the API requires a Hermitian K, use [[0, i], [−i, 0]] instead. The respective answers are +2 and −2.
- If zero dimensions are permitted, distinguish an empty output from a nonempty output with zero contraction length. For an ordinary sum of products, [2, 0] times [0, 3] gives six zeros. Accumulation into a previous result may require retaining its values.

When replacing a materialized adjoint, check whether the resolved contraction API supports conjugation on the required operand. Verify both values and allocations. A high-level expression may still create a temporary. If a fixed operand must be transformed, consider preparing it once and invalidate it when the input changes.

## Check solver semantics

For Cholesky, independently verify which input triangle the backend reads and which factor it returns. Selecting an upper factor need not change the triangle read. Check separately whether the backend may overwrite the matrix or right-hand side.

A distinguishing fixture has diagonal entries 1, upper entry 0.999 and lower entry 1.001. Mirroring the upper gives a second Schur pivot of +0.001999 and ordinary Cholesky succeeds. Mirroring the lower gives −0.002001 and the factorization should fail at the second pivot. Use asymmetric storage only where the interface permits a single authoritative triangle. If full symmetry is required, test the caller's conversion separately and supply a symmetric input to the solver. For complex Hermitian matrices, mirror with conjugation.

Use the authoritative original matrix and right-hand side to verify the residual. A useful scale is ‖A‖‖x‖ + ‖b‖, with a separate absolute check when the scale is zero. Include a known solution and a failed factorization when relevant. Check failure position, untouched outputs and error propagation only as required by the caller.

For a discrepancy, inspect the first mismatching intermediate. Check layout, conjugation, dtype, reduction order and conditioning before changing tolerances. Use exact checks for shapes, index maps and status codes. Justify numerical bounds with the operation and input scale.

## Check gradients independently

For a smooth real scalar loss L and direction v, compare the autodiff directional derivative with `(L(x + h v) − L(x − h v)) / (2h)`. Use several step sizes, fixed inputs and higher precision where supported. Look for agreement before cancellation dominates. For complex inputs, perturb real and imaginary components separately and convert the library's gradient convention to real directional derivatives before comparing. Avoid singular points and nondifferentiable branches for this check.
