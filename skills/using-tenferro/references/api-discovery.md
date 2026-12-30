# Find an existing operation in the resolved source

## Locate the exact code

Run from the consuming Rust workspace. Match the caller's manifest, package, target, default-feature policy and enabled features. The example assumes a locked project, the host target and default features. Use the build target for `cargo tree --target` and `cargo metadata --filter-platform` when cross-compiling.

```sh
cargo tree --locked -e normal,features
cargo metadata --locked --format-version 1 |
  jq -r '.packages[] | select(.name | startswith("tenferro-")) |
    [.name, .version, .id, .manifest_path] | @tsv'
```

Use any available JSON reader in place of jq. Match the package IDs to the caller's dependency tree. Metadata can include unrelated workspace members, dev dependencies and alternate versions. Include test or build dependencies when investigating those targets. For ambiguous types or missing features, use `cargo tree --locked -d` and `cargo tree --locked -e features -i <package-id>` with the relevant build flags.

Read the crate beside its resolved manifest. Follow the library target's `src_path` if the entry point is nonstandard. This works for registry, Git, patched and local path sources. Check the actual Git revision or local edits where relevant. Keep the caller's lockfile and dependency policy intact. Avoid choosing a cache directory by version alone or relying on upstream main.

If the source is missing, use the project's allowed dependency retrieval workflow for that resolution. Respect offline constraints. If still unavailable, state what could not be checked and limit conclusions to evidence from existing callers and build results.

## Search by behavior

1. Inspect existing wrappers, imports and tests in the caller. Translate the request into an indexed expression or data movement requirement. Search synonyms across the relevant resolved crates.
2. Follow public re-exports, extension traits, trait implementations and generated methods. If a literal function search fails, inspect operation registries, macros and examples. A private kernel or a transitive dependency alone does not establish a callable public API.
3. Read the signature, documentation and implementation for the selected backend. Check feature gates, dtype, rank, strides, ownership, device, recording and error behavior. Look for default implementations that allocate, copy, synchronize or reject the requested case.
4. Check a matching test or example and verify the chosen path in the consumer with a focused build or test. Preserve project settings. If real hardware is unavailable, distinguish host compilation from device support.

| Requested behavior | Search before implementing |
| --- | --- |
| Compute AᴴB without a temporary | Conjugation flags, contracted axes, adjoint products and existing views |
| Write a product into existing storage | Destination methods such as `_into`, overwrite versus accumulation, output layout and aliasing |
| Repeat a transform on the same grid | Reusable executor, plan ownership, in-place transform and scratch requirements |
| Process many independent slices | Batch axes, strided views and backend batch support before a per-slice loop |

For example, in tenferro 0.17.0 a search for a destination contraction can lead to `TensorDot::dot_general_read_into` in `tenferro-tensor/src/backend.rs`. The CPU implementation in `tenferro-cpu/src/exec_session.rs` selects overwrite semantics before forwarding to the accumulation path. Verify the actual caller's types and backend before using this pattern. Accepting an output buffer alone does not prove zero internal allocations.

## Decide and report

Reuse a compatible public operation or compose existing ones. If only a boundary conversion is missing, isolate that conversion. If a custom path is necessary, implement only the unsupported part and add a distinguishing test. When the choice matters, briefly cite the resolved crate version or revision, symbol, source location and decisive constraint. Scope negative findings to the crates, features and backend inspected.
