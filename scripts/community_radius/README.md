# Reproduce the community-recovery comparisons

Run from the repository root. The archived graph scores can be summarized and plotted without refitting. Each compressed JSON holds a single paired graph. The example NPZ files include fitted factors, degrees and labels.

```sh
radius_build=$(mktemp -d)
uv venv --python 3.13.7 "$radius_build/env"
uv pip install --python "$radius_build/env/bin/python" --link-mode copy \
  -r analysis/community_radius_requirements.txt \
  -r analysis/negative_sampling_control_build_requirements.txt
run_radius() { uv run --no-project --python "$radius_build/env/bin/python" python "$@"; }
export PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run_radius scripts/community_radius/summarize.py
run_radius scripts/community_radius/plot.py
```

For new fits, build the native kernels. These commands use macOS Accelerate. On Linux link the expected-negative kernel against an installed CBLAS implementation (for example `-lopenblas` in place of `-framework Accelerate`). The Gensim build installs the repository's signed-dot fix in the isolated environment. Every training call also assigns integer-node frequencies explicitly to the corresponding vocabulary slots.

```sh
src=scripts/community_radius
export RADIUS_SGNS_LIB="$radius_build/tape.so" RADIUS_TRACE_LIB="$radius_build/trace.so"
export RADIUS_EXPECTED_LIB="$radius_build/expected16.so" RADIUS_EXPECTED64_LIB="$radius_build/expected64.so"
c++ -std=c++17 -O3 -ffp-contract=fast -shared -fPIC "$src/sgns.cpp" -o "$RADIUS_SGNS_LIB"
c++ -std=c++17 -O3 -ffp-contract=fast -shared -fPIC "$src/trace.cpp" -o "$RADIUS_TRACE_LIB"
c++ -std=c++17 -O3 -ffp-contract=fast -shared -fPIC -DCOMMUNITY_RANK=16 "$src/expected.cpp" -framework Accelerate -o "$RADIUS_EXPECTED_LIB"
c++ -std=c++17 -O3 -ffp-contract=fast -shared -fPIC -DCOMMUNITY_RANK=64 "$src/expected.cpp" -framework Accelerate -o "$RADIUS_EXPECTED64_LIB"
run_radius scripts/build_control_gensim.py --work-dir "$radius_build/gensim" --install
run_radius scripts/check_control_gensim.py
run_radius "$src/check.py"
run_radius "$src/run.py" full
run_radius "$src/run.py" native
run_radius "$src/expectation.py"
run_radius "$src/dose.py"
run_radius "$src/bridge.py"
run_radius "$src/bridge_check.py"
run_radius "$src/matrix.py"
run_radius "$src/reference_check.py"
run_radius "$src/summarize.py"
run_radius "$src/plot.py"
```

The full-gradient, native and expected-negative runners resume completed replicates after checking their source and environment signatures. Use `--out` with a fresh directory to refit those stages independently. The summary verifies graph and corpus hashes across comparisons. The reported intervals resample whole graphs with a fixed seed. The [design](../../analysis/community_radius_protocol.md) defines the primary conditions, and the [results](../../analysis/community_radius_findings.md) explain the score and the two swaps.
