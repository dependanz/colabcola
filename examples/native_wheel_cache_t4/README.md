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

## Accepted live result

On December 3, 2026, one matched triplet passed with the verifier at
`fab6b74952f86fc652698e6861eaaee6a9e4ea9d`. Each case ran on a separate fresh
Colab T4 allocation with Python 3.12, PyTorch 2.7.1+cu128 and CUDA 12.8.

| Case | Environment setup | Allocation elapsed | Native wheel |
| --- | ---: | ---: | --- |
| Uncached control | 433.810 s | 511.202 s | Built with ordinary pip provisioning |
| Cold | 461.246 s | 527.817 s | Built and uploaded 727,752 verified payload bytes |
| Warm | 219.229 s | 403.827 s | Restored and installed the exact wheel without compiling |

The cold wheel build took 196.342 s and publication took 12.627 s. Warm native
wheel provisioning took 13.481 s, including lookup, validation and install.
Warm environment setup saved 214.581 s (49.5%) against the uncached control. The cold run added
27.436 s of setup overhead against that control, leaving 187.146 s net setup
savings after the first reuse. Break-even was one reuse in this triplet.

The verifier matched the runtime, toolchain and resolved package evidence.
Across job-specific Conda install paths it compares the Python package archive
and ABI. Cold and warm had the same frozen job, cache key, runtime fingerprint,
Python executable, wheel SHA-256 and installed native library SHA-256. All three
runs passed the backward check, produced the same raster hash and released their allocations.
The warm run ended with `M5 T4 WARM ACCEPTED`.

| Evidence | Value |
| --- | --- |
| Control run ID | `bce6391fd0f34bc1adbca404791b36b4` |
| Cold run ID | `77eaa679c44d4ebc9e8c7e0d5f64235d` |
| Warm run ID | `340f9bc6d56b46ffbf7511bc414cc4ea` |
| Wheel SHA-256 | `42965f345477b09e00f25f229c90eeea0885bd85a969dee29b5c6f2837a0a2ee` |
| Installed native library SHA-256 | `ec6c6151e05f9b11330f4ab9a456a04b166d0a2ef9830b8da2a8ff1380995d8c` |
