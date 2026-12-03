# M5 CPU native-wheel cache proof

Run one cold case and review its receipt before requesting one warm case.
The case runner uses the controller's read-only preflight and exact-plan
approval. Each case allows one standard CPU allocation, a total managed
budget of 900 seconds and a workload timeout of 60 seconds.

Build and install the candidate's Colab Cola wheel in the controller
environment. The online preflight verifies the installed wheel RECORD. An
editable install or source-only `PYTHONPATH` is suitable for offline preparation
and cannot satisfy that check. The configured profile's token helper must be
bound to the same Python executable. Run `python -m colabcola login --profile default`
from the new controller if the helper path needs rebinding. This updates the
profile's helper to point to that Python.

From the repository root with the verified wheel installed, run:

```bash
suite="$HOME/colabcola-m5-cpu-$(date +%Y%m%d-%H%M%S)"
python examples/native_wheel_cache_cpu/cpu_proof.py run --suite "$suite" --case cold --profile default
```

A new suite freezes a unique trial identifier. The warm case uses the same
recipe and frozen job on a separate allocation. The runner verifies the cold
publication and release before preparing a warm case:

```bash
python examples/native_wheel_cache_cpu/cpu_proof.py run --suite "$suite" --case warm --profile default
```

Use `prepare` for an offline packaging check or `verify` to recheck a completed
case without launching. A refused preflight can be retried explicitly on the
same prepared plans once the cause is resolved. If a launch has started,
inspect the workflow journal and `launch.log` for that original case. A missed
warm cache or changed compatibility fingerprint is an incomplete cache proof.
The runner makes no replacement allocation. For a new trial, choose a new
suite path and keep the previous evidence.

This CPU test checks exact wheel reuse, installed native library identity,
numerical output, verified artifact recovery, and owned runtime release. The
small extension is a functional test. M5's performance comparison requires a
representative native workload and matched uncached, cold, and warm timings
on distinct T4 runtimes.
