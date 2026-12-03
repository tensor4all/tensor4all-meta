# The tensor4all agent swarm

Status: moved. This page is kept only as a pointer.

The current design is
[docs/design.md in shinaoka/agent-swarm](https://github.com/shinaoka/agent-swarm/blob/main/docs/design.md)
(private for now; ask the owner for access). Earlier versions of this page
described a design with chiefs, containers and per-project rooms; that design
was replaced and is no longer current.

What it means for tensor4all today:

- The swarm reviews and merges tensor4all pull requests, including those
  labelled `xreview:requested`. A pull request labelled `merge:maintainer` is
  left to the maintainer who labelled it; see
  [`contributing/README.md`](../contributing/README.md#labels).
- The rules tensor4all agents follow, the swarm included, stay in
  [tensor4all-agent-rules](https://github.com/tensor4all/tensor4all-agent-rules).
