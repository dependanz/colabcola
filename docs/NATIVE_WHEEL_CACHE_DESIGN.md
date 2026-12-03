# Selective native-wheel cache design (#51)

Status: selective native-wheel provisioning, prefix-cache phase telemetry and
offline acceptance are implemented. The live CPU cold/warm proof and the
[matched T4 benchmark](../examples/native_wheel_cache_t4/README.md#accepted-live-result)
passed. The T4 result covers one matched uncached, cold and warm triplet.

Baseline: dev 9b675d28ba2b58d4ba0da5de048272ea720c32b8, integrated acceptance
PR #56. Keep the original G1, G2 and G4 evidence intact.

## Evidence and objective

The full PyTorch 2.7.1+cu128 / CUDA 12.8 T4 pipeline functionally passed in
three independent managed allocations. G1 uncached train setup was 276.71 s,
including 204.20 s for PyTorch/dependencies and 41.64 s for the local native
package. G2 built in 257.71 s but spent 207.71 s constructing a gzip prefix
archive that exceeded the 4 GiB compressed bound before upload; no usable
cache was published. G3 was not launched. G4 uncached train setup was
239.32 s, including 41.34 s for the native package. All three separately built
native wheels were about 132 KiB. Their hashes differ: neither equal package
version nor numerical equivalence implies byte identity across builds.

Preserve the selected expensive wheel independently of the prefix. The initial
goal is to skip that package's rebuild, not to eliminate framework installation.
Require a measured positive amortized benefit on a selected realistic expensive
native-build workload before claiming performance acceptance. G1/G2/G4 are
historical controls, not matched repetitions on a new implementation.

## M1: storage contract

Use a distinct private Drive index namespace, native-wheel-cache-v1-, derived
from a canonical 256-bit build key. An index commit binds that complete key to
one safe wheel basename, exact size and SHA-256, the exact content-addressed
private-asset commit reference and the measured cold wheel build duration.
Reuse PrivateAssetStorage for the wheel bytes (the existing immutable private
asset protocol, not the full-environment archive protocol). There is no shared
global catalogue, cross-account lookup, public URL, or permission change.
Identical wheel bytes may be deduplicated within the selected owned, unshared
Drive parent through that existing asset protocol. Index and payload namespaces
are separate. Verify the parent and every index object/reference's ownership,
unshared state, exact parent, kind and namespace. Independently verify the
content-addressed asset identity and its complete bytes before installation.

Limit each wheel to 256 MiB, each index to 16 KiB, and reuse 8 MiB chunks with
hash readback and commit-last publication. Transfer deadlines are absolute and
finite. Source verification is bounded and descriptor-based; reject symlinks,
nonregular files, changed bytes and invalid basenames. Restore into a caller-owned
temporary directory with a new filename and no overwrite. The storage layer
does not parse/execute wheel contents or establish ABI compatibility; M2 must
verify those before any install.

A missing index is a miss; corruption or out-of-scope metadata is an error,
not a hit. The runtime may cold-build on these pre-install failures. Do not
repair a corrupted remote commit in place or delete an unrelated object.
Publication after an already existing identical index may report reuse; do
not claim new verified upload bytes. A different artifact observed for an
existing build key is a publication conflict, not proof that either native
binary is interchangeable. Two racing equivalent-key publishers may still
create independent valid immutable indexes; select a deterministic newest
index and verify its referenced asset. Failed publication may leave orphaned
immutable content-addressed chunks/asset commits, never a success claim or
automatic deletion. Drive metadata/hash verification is integrity/scope
checking within the authorized account, not a signed software publisher trust
system.

## M2: explicit recipe and build integration

Per-environment recipe syntax:

```toml
[environments.train]
python = "3.12"
cuda = "12.8"

[environments.train.pip]
packages = ["torch==2.7.1+cu128"]
no_build_isolation = true
cached_builds = ["./native"]
```

A short ordered list of explicitly selected packaged local source directories,
not index requirements, mutable Git refs, implicit pip caches, or arbitrary
workload-produced wheels. Provision ordinary conda/pip dependencies and declared
embedded wheels first. Require build prerequisites to be declared in that same
environment. Remove the selected source from ordinary pip packages/requirements
(the same source must not be installed twice); validate this at packaging.
Use a fresh owned wheel-build directory, invoke pip wheel with no dependency
resolution/no build isolation, require one matching bounded wheel, and use
verified offline pip install with no dependencies. Preserve order if multiple
builds depend on earlier builds. No source build for a verified compatible hit.
Check pip and the resolved environment after install. If verification fails
before installation, fall back to ordinary cold build when time permits.
If installation has begun and fails, fail environment setup rather than execute
a possibly partially modified prefix; a safe full-prefix rebuild would be a
separate recovery feature. Successful cold installation is not invalidated by
optional publication failure.

Initially disallow combining cached_builds with whole-prefix cache=true in the
same environment; different environments can opt into different strategies.
Cache remains opt-in and existing jobs retain their behavior. Keep standalone
notebook/no managed storage behavior explicit: build locally, no Drive discovery.
No token or storage capability enters the build/workload subprocess.

The key must conservatively bind full frozen job identity (including local
sources and private inputs), declared build path, manager and cache implementation
identity, actual runtime image/host package/CPU/GPU/driver fingerprint, resolved
Python version and SOABI, toolchain/CUDA identity, exact target GPU architecture,
resolved build dependency evidence including relevant framework ABI facts and
earlier selected wheel identities. Do not infer CPU ISA or CUDA compatibility
from wheel tags alone. Exact CPU matching in v1; no portability projection.
Normalize evidence that contains runtime-specific absolute paths only where the
same semantic identity can be proven, or retain the paths conservatively.
Require same stable build/install prefix or an explicitly documented relocatable
wheel contract; same-job prefix is sufficient for the initial repeated-job use
case. Missing compatibility evidence bypasses caching, not validation. Validate
filename tags against the actual target interpreter and inspect the archive with
strict path/entry/expanded-size bounds and no special/link members. Verify the
exact stored wheel bytes before installation; verify actual installed native
library and computation in acceptance. No promise that arbitrary build scripts
are hermetic or that every package/version constitutes a complete ABI identity.
Do not claim reuse across source/job changes until a narrower build-input contract
is designed and proved.

### M2a implementation checkpoint

The initial admission helper is separate from runtime dispatch:
`src/colabcola/native_wheel_runtime.py`. This intentionally does not yet add
`cached_builds` to the parser/schema or enable lookup/install. M2b must wire
all required validation and fail closed on incompatible or corrupted wheels
before any install. Do not accept an unused recipe option.

- Verify the selected local source tree against every frozen member, including
  exact bytes; reject symlinks, new/generated members and unexpected acquired
  inputs inside that source directory. Limit selected source to 512 MiB and
  20,000 files / 40,000 directory entries. Full job identity still binds other
  source/data declarations; arbitrary local build scripts are trusted code,
  not hermetic or sandboxed.
- Extend exact host compatibility with the set of observed CPU vendor/family/
  model/stepping/flags identities, not core count or processor IDs. Require
  the flag intersection to agree with the existing runtime fingerprint.
- A target-interpreter -I probe fingerprints the interpreter, SOABI/extension
  suffix, compiler files, resolved distribution metadata (METADATA and
  available WHEEL/RECORD/direct_url/INSTALLER) and PyTorch C++/CUDA ABI/config.
  The conda inventory must carry exact package hashes. An absent RECORD or
  legacy `.egg-info` metadata requires exact conda ownership of the metadata file.
  Both single-file `.egg-info` and directory `PKG-INFO` are hashed. A missing or
  unsupported observation prevents cache reuse. Metadata and package hashes
  do not rehash all installed framework binaries or establish hermeticity.
- Require exact CUDA toolkit/torch CUDA match and explicit declared
  TORCH_CUDA_ARCH_LIST when a selected CUDA environment includes torch.
  Target GPU/driver and CPU identity are bound separately. Stable same-job
  prefix is intentional. M2b should also use stable owned wheel staging
  paths so earlier installed selected wheels do not introduce random
  direct_url/RECORD metadata into later build identities.
- Validate the compressed wheel limit (256 MiB), expanded limit (1 GiB),
  maximum 20,000 ZIP entries, 16 MiB central directory, and 8 MiB metadata
  members before admission. Reject unsafe/duplicate/colliding paths,
  unsupported ZIP layouts, encrypted/link/special members, inconsistent
  SHA-256 RECORD coverage, unsupported relocation destinations, non-x86_64
  shared-object headers and wheels without native shared objects. Initially
  only purelib/platlib .data destinations and unsigned SHA-256 RECORD are
  supported. A separate -I tag probe uses the selected pip's vendored
  packaging implementation to verify filename/distribution/version/tag
  agreement and compatible platform tags; this does not import the wheel.
  Actual native ELF load and numerical results require M4/M5.
- These bounds and narrow wheel contract are initial engineering decisions,
  not an assertion that all valid Python wheels are eligible. Unsupported
  cached artifacts must not be installed. Do not silently promise support
  for arbitrary source/build layouts.


### M2b implementation checkpoint

The `pip.cached_builds` field is now implemented on the feature branch. It
accepts one to eight nonoverlapping packaged local source directories per
environment and requires `no_build_isolation = true`. Whole-prefix cache and
selective caching cannot be combined within one environment; separate named
environments may choose separate modes. Ordinary pip packages and requirements
and acquired inputs must not overlap the selected build source. Package
sources must be self-contained within the selected directory. The selected
package is not an ordinary pip dependency: existing dependencies, including
compiler, framework, setuptools/wheel or another build backend, must be
provided separately. An already-installed distribution is refused rather
than overwritten.

Build source bytes are copied to stable, owned staging while checking the
frozen manifest, with bounded reads and deadline checks. The isolated pip
wheel invocation uses --no-index, --no-deps, --no-build-isolation and
--no-cache-dir; it must produce exactly one admitted native wheel. User build
scripts remain trusted code, not a sandbox. Install the admitted wheel without
index or dependency resolution, then verify installed native library SHA-256,
version and distribution evidence in the selected interpreter and run pip
check. Publish a cold wheel only after those checks. An optional lookup or
admission failure before installation permits a cold build; an installation
failure is fatal. Standalone execution builds and installs without any Drive
lookup. A successful hit does not skip ordinary dependency provisioning.

Reports retain state, key, exact wheel, installed native evidence, build,
lookup, admission, install, validation and publication timings. The optional
lookup (including compatibility probe) and publication operations are each
bounded by 60 seconds and the remaining setup/workload reserve. Actual
performance remains to be measured; no change to full-prefix limits yet.
Local test rehearsal uses a real pip PEP 517 build and C compiler, the actual
worker/storage/ZIP validation and extension import, but simulated conda
inventory and fake Drive; it does not establish actual Colab CUDA reuse.

## M3: prefix economics and measurement

Do not raise the 4 GiB compressed/12 GiB expanded/200,000-entry bounds or 300 s
optional-operation cap just to make G2 pass. Measure archive creation, transfer
and remote verification, download, extraction and validation separately.
An early bounded metadata walk can reject provably impossible expanded-size or
entry counts; estimating compressed size or throughput is not proof. Design an
explicit conservative opt-in admission/cost policy with bounded sampling and
clear skipped/unknown states, preserving hard limits and normal fallback.
Never spend the remaining workload/finalization reserve on an optional cache.
For a compatible cold/warm pair report cold build B, additional publication P,
warm retrieval/install R, signed savings B-R and the smallest integer n with
n(B-R)>P if B>R. Compare to a matched uncached control too; do not treat cold
publication versus warm elapsed as evidence of savings. Record allocation time
and private-data transfer separately, including repetitions/variance.

### Compare measured runs

Use the same elapsed-time boundary for a matched uncached control, a cold run
that successfully publishes, and a verified compatible warm hit. For example,
use the named environment's elapsed time for all three and report allocation
time separately. Keep the dependency and workload inputs fixed, verify the
cold/warm artifact identity, and report repeated measurements and variation.
A failed publication or fallback run can quantify overhead and belongs in the
failure evidence, but cannot establish warm reuse savings.

Run the offline calculator with the observed durations:

```bash
python benchmarks/cache_economics.py --uncached-seconds 40 --cold-seconds 50 \
    --warm-seconds 35 --warm-reuses 3
```

The numbers above are illustrative. The script reports cold overhead as the
observed cold minus uncached time, so differences between allocations can
affect that number. Its break-even count is the first reuse count with
strictly positive net savings. It reports a null break-even count when the
warm phase shows zero or negative savings relative to the uncached control.
For a compatible native-wheel pair, a phase-level comparison can instead
measure the explicitly selected package over the same build, install and
validation boundary in each run. Record the full environment comparison
alongside it.

### Prefix admission and phase telemetry

For an opt-in whole-prefix cache, scan metadata for at most five seconds
before opening an archive, under the existing publication deadline. A definite
entry or expanded-size violation skips optional publication and preserves the
ready environment. If the scan budget expires, continue under the same outer
deadline and the original archive limits. A completed scan establishes only
entry and expanded-size counts. Compression still enforces its own byte limit
and the archive writer independently rechecks the prefix and file bounds.

The environment result records the preflight decision and duration, the archive
size, expanded size and entries when a complete archive exists, and the following
timings:

- `archive_total_seconds` includes compression, local archive writes and
  flushing, and the archive digest. `archive_digest_seconds` is its digest
  subphase.
- `publish_transfer_seconds` includes local chunk preparation and all storage
  work. `publish_transfer` reports Drive catalog, upload and verified
  readback times and verified payload bytes. A deduplicated object contributes
  readback and no new verified upload bytes.
- `lookup_download_seconds` covers storage lookup and download.
  `restore_transfer` reports catalog, commit read and verification, member
  read and verification, and payload bytes after the complete download passes
  verification. `extraction_seconds` includes local archive verification,
  recorded separately as `archive_verify_seconds`. `validation_seconds`
  measures the subsequent restored environment checks.

Totals include their subphases. Payload bytes exclude HTTP overhead, and times
from failed phases record time spent before failure. Treat the timing fields as
observations for matched runs. They should inform any compressed-size or
throughput prediction once representative measurements exist.

Parallel chunk transfers, codecs and broader cross-job deduplication are
investigations, not preselected optimizations. Do not trade verification or
privacy for throughput. Scope independent workload-time wheel publication and
a general build-once command separately from the initial provisioning contract.

## M4/M5: acceptance

- Local actual subprocess build/install and protocol tests: hit with exact
  wheel bytes, no native rebuild, source/ABI/CPU/GPU/implementation invalidation,
  corrupt or unavailable data fallback, malicious references, interrupted
  publication, deadline and size bounds, standalone bypass, unchanged legacy
  recipes, owned release and no credential leakage. Ubuntu/Windows CI.
  The real Linux fixture also exercises Drive access denial, interrupted index
  publication followed by a cold retry, edited native source, and an installed
  binary whose hash differs from the admitted wheel. A failed dependency check
  after a cold install and a failed installed hash after a warm install must
  both prevent workload execution and publication. The standard regression
  matrix installs the JSON Schema test dependency to exercise the recipe schema.
- Bounded CPU acceptance, then separate fresh T4 allocations for matched
  uncached control, cold wheel build/publish, and warm wheel restore/install.
  Require actual resolved compatibility, identical cold/warm wheel digest and
  installed library, exact numerical output, verified recovery and release.
  No speculative warm run after failed publication; no automatic retries to
  obtain a matching host. Include a representative expensive native extension
  and matched repetitions before claiming positive amortized savings.
- Revisit G3's original full-prefix objective explicitly: do not relabel a
  selective-wheel hit as a full-prefix hit. Keep #39 and #51 open until the
  accepted release scope and benchmark are established.
