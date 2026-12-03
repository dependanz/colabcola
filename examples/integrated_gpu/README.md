# Integrated GPU acceptance (issues #39 and #51)

This suite uses the merged v0.2.0 development baseline and adds only acceptance
fixtures. It is a representative synthetic two-Python, shell-driven CUDA
pipeline, not a benchmark of an actual research model or all CUDA extensions.

The suite initializes a unique, reproducible 1 GiB synthetic private asset with
distinct SHAKE-256 blocks. The three generated recipes bind that same input and
same project bytes. G2 and G3 use exactly the same recipe and job identity,
with separate run directories and allocations. Do not use personal data.

| Case | GPU | Whole-prefix caching | Expected terminal outcome |
|---|---|---|---|
| G1 | T4 | Off | Success; uncached control |
| G2 | T4 | Train environment only | Success; cold miss and publication desired |
| G3 | T4 | Same exact cached recipe | Success; compatible hit desired |
| G4 | T4 | Off | Deliberate evaluation-stage workload timeout |

All cases request standard RAM, at most one allocation, 3600 s total managed
budget, 60 s finalization reserve, 600 s workload timeout (120 s for G4).
The total budget includes first private-asset staging. The environment cache
retains its existing 4 GiB compressed / 12 GiB expanded / 200,000 entry and
300 s optional-operation limits; the suite does not circumvent them.

Python 3.10 prepares features from the fully hashed private input. Python
3.12 with PyTorch 2.7.1+cu128 and pinned CUDA 12.8 toolchain builds a real
extension wheel during provisioning, then executes a CUDA operator using
the installed shared library. The operator is the previously tested
CUDA example; building it in a pip wheel during provisioning is new.
Python 3.10 evaluates the exact numerical output. Each stage uses the
packaged Bash entry point, and publishes a marker last. The third stage of G4
writes an unprotected partial output and waits for the actual workload timeout.

## Run

From a verified wheel installation with an existing selected profile:

```sh
python examples/integrated_gpu/suite.py init --suite "$HOME/gpu-acceptance-new"
python examples/integrated_gpu/suite.py run --suite "$HOME/gpu-acceptance-new" --case G1 --profile default
```

Inspect the G1 report before starting G2. Use the same suite and interpreter,
changing only the case argument to G2, G3, then G4. Each invocation prepares,
preflights and launches only that case. Existing case workspaces are refused
rather than reset. If standalone preflight refuses admission before launch,
inspect its saved report and resolve the cause. Then explicitly use the same
case with `--resume-prepared`: the runner requires the original prepared plan,
zero attempts, no deadline or launch evidence, and a matching prior CLI receipt.
It reruns preflight without repackaging. Inspect active assignments in Colab;
release only sessions you know are no longer needed. An intentional concurrent
session may be explicitly allowed with `--allow-active-assignment ENDPOINT`
(repeat for each known endpoint); this is passed to both preflights and never
automatically inferred. Do not start another allocation after a failure without
reviewing the evidence. G3 is blocked unless G2 functionally passed and
published a cold cache. If G2 did not publish or G3 cannot find a compatible
hit, retain the actual outcome and decide the release/cache scope; G4 is still
a separate uncached diagnostic test after G1 passes. Do not weaken the
exact CPU compatibility policy to obtain a hit.

For saved evidence (no allocation):

```sh
python examples/integrated_gpu/suite.py verify --suite "$HOME/gpu-acceptance-new" --case G1
python examples/integrated_gpu/suite.py compare --suite "$HOME/gpu-acceptance-new"
```

Each case retains the public CLI output and exit code in integration-cli.json,
the standalone preflight reference in integration-intent.json, the standard
workflow journal and launch.log, and the verification report in
integration-acceptance.json. Comparison uses the per-case reports; reverify
them before relying on a comparison. G4's managed exit 3 is expected; the
acceptance wrapper succeeds only if verified failure evidence matches the
intended scenario. No deliberate OOM, auth outage, or live transport fault
is induced; earlier targeted offline acceptance covers these paths.

## Performance interpretation

Functional acceptance and cache acceptance are separate. G2 can succeed
functionally yet fail to publish within the optional cache bounds. G3 can
functionally succeed on a safe rebuild instead of a hit; it does not establish
reuse. G2 and G3 must use identical job/cache identity and compatible
fingerprints on distinct allocations, with the same installed native-library
digest and no warm reinstall. The comparison also requires matching
observed host CPU/GPU/ABI/package facts and resolved environments for a
matched uncached control. The uncached workload does not expose the full
cache release-tag identity; the observed comparison is not proof of identical
image/infra conditions. Single-run timings do not quantify variance.
Controller elapsed includes private staging and release; report allocated
duration and environment setup separately. Do not interpret cold-publishing
versus warm controller time as savings versus uncached setup. No change to
the production caching policy, independent native-wheel cache, archive codec,
or transfer implementation is made by this fixture.
