# Matched T4 native-wheel benchmark

This benchmark uses the nvdiffrast source revision already pinned by the
GaussianAvatars example. It builds the actual CUDA rasterizer and verifies a
deterministic raster plus a real gradient on a T4. The source is acquired from
its upstream Git repository and packaged with its license. No face or training
data is used.

Use the same verified controller wheel and profile for all three cases. Run
from the repository root. Each invocation permits one standard T4 allocation,
a managed budget of 1,800 seconds and a workload timeout of 180 seconds.

```bash
suite="$HOME/colabcola-m5-t4-$(date +%Y%m%d-%H%M%S)"
python -m examples.native_wheel_cache_t4.t4_proof run --suite "$suite" --case control --profile default
python -m examples.native_wheel_cache_t4.t4_proof run --suite "$suite" --case cold --profile default
python -m examples.native_wheel_cache_t4.t4_proof run --suite "$suite" --case warm --profile default
```

Run each case after inspecting its predecessor's acceptance. The control uses
ordinary pip provisioning from the pinned source. Cold and warm use the same
frozen opt-in job. The cold case builds and publishes the native wheel. The warm
case must restore and verify that same wheel, install it and verify its native
library without recompilation.

The harness verifies frozen source and environment declarations, checks the
observed runtime image, hardware, driver, runtime ABI, compiler and resolved
packages, and requires the same exact numerical raster output. It reports
elapsed named-environment setup and allocation time separately. Comparison
uses uncached minus warm setup time for savings per reuse, and cold minus
uncached setup time for additional cold overhead. Break-even is the first
reuse count at which net savings are strictly positive.

Use `prepare` instead of `run` to acquire and package without allocation, or
`verify` to check an existing case. Existing launch evidence blocks relaunch
from this harness. An incompatible host, unsuccessful publication or warm
miss leaves the triplet incomplete. Start each repetition in a fresh suite.
One successful triplet measures one observation. Additional matched triplets
are needed to characterize variation.
