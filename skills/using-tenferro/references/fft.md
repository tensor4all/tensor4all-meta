# FFT correctness and reuse

## Establish the transform convention

Inspect the resolved FFT crate and backend. Record the transformed axes, lengths, exponent sign, frequency ordering, forward and inverse scaling, and where precision changes. For a column-major [nx, ny, nz, batch] array of independent volumes, transform axes 0, 1 and 2. Exclude the batch length from the normalization.

Let N be the product of the transformed lengths. With unscaled transforms in both directions, a round trip gives N times the input. With forward and inverse scale factors a and b, expect a × b × N times the input. Verify each direction separately. A round trip can hide swapped signs or compensating scale errors.

- Compare a small asymmetric grid against a direct discrete Fourier sum. Use distinct complex amplitudes per batch and a shifted impulse to expose phase, axis and batch mixing errors.
- For an unscaled forward transform with negative exponent, [1, i, −1, −i] has value 4 at bin 1 and zero elsewhere, up to roundoff. With positive exponent the peak is at bin 3.
- For real-to-complex transforms, identify the packed axis and keep its original length. A packed length of 5 can represent either 8 or 9 samples. Specify the original length on inversion, check Hermitian symmetry across all transformed axes and require real values at self-conjugate frequencies within roundoff.
- If compatibility requires rounding after a transform, test that boundary before changing storage precision. Computing in lower precision can differ from rounding the completed result.

## Detect aliasing in products

Check whether the caller expects circular convolution or an unwrapped spectrum. Multiplying two complex modes adds their frequency indices. Conjugating the second subtracts its index. On a length-8 grid, signed modes +3 and +3 produce +6, which aliases to −2 (bin 6). On a length-13 grid, +6 and −2 are distinct. Test that the product has no spurious −2 component after padding. A round trip alone cannot reveal this collision.

For each axis, suppose the inputs have integer modes |k| ≤ K₁ and |k| ≤ K₂, with no shifts. Let S = K₁ + K₂. These conservative grid lengths M avoid wraparound into the requested bins.

- For the entire product, use M ≥ 2S + 1.
- For only |k| ≤ Kout, use M ≥ max(2K₁ + 1, 2K₂ + 1, 2Kout + 1, S + Kout + 1). The first three bounds represent each input and the requested bins distinctly. The last prevents a product mode from aliasing into a retained bin.

For shifted or asymmetric support, check whether any unwanted product mode differs from a requested mode by a nonzero multiple of M. Embed signed frequencies before multiplication, handle even-length Nyquist bins according to the caller's convention and adjust normalization for the new length. Compare against a small direct sum near the boundary. For an intentionally periodic or compatibility path, preserve the specified grid and scaling.

## Tune repeated calls

Measure planning, input packing, execution and copying separately. Check whether the convenience call keeps its plan across calls. If repeated setup dominates, reuse a compatible executor and scratch according to the backend's concurrency rules. Check plan compatibility when lengths, axes, direction, dtype, layout or backend change. Exercise A → B → A shapes to catch stale state or cache churn.

Consider an in-place transform if the caller can consume the input and the API permits the layout. Verify whether internal scratch is still allocated. Compare batch widths at both one worker and the intended concurrency using [memory and batching](memory.md). Check numerical agreement before adopting a different implementation.
