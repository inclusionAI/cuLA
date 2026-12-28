# KDA training primitives

These files contain the KDA training and context-parallel primitives used by
cuLA from [FLA v0.5.0](https://github.com/fla-org/flash-linear-attention/tree/3a9ce1c83a13994d824dbb3421e2989d330bb38b).
The upstream MIT license is included in this directory. Imports are private to
cuLA. The common delta-state forward wrapper calls its Triton kernel directly.
Upstream layers, models, backend discovery and unrelated operators are omitted.

Kernel launch sites supply fixed tiles, warp counts and pipeline depths.
The training path reuses cuLA’s packed sequence metadata helpers.
Measure packed KDA forward and backward shapes before changing launch settings, including
the two-rank state exchange for context parallelism.

When updating, compare against the pinned source and run the SM90 and SM100
training reference tests and the distributed KDA context-parallel test.
