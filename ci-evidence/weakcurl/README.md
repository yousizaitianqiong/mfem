# H(curl) WeakCurl comparison for MFEM #5702

This driver measures the forward `MixedVectorWeakCurlIntegrator::AddMultPA` operation on hexahedra. It compares the standard matched-basis path on one device across the two revisions below. The mixed-basis check compares the partial-assembly result with full assembly on eight elements and exits with status 2 if the maximum absolute difference exceeds `1e-11`. [MFEM review](https://github.com/mfem/mfem/pull/5702#discussion_r4784507406)

| Arm | MFEM revision |
| --- | --- |
| `master` | `dfa8f4edb44553e1bbfab196b559d64292c1dac6` |
| PR #5702 | `16da4539e75be9a410fd6af4f717a375241ca3ce` |

## Build

Run the following in Bash on Linux from the directory containing this README. Use Git, CMake 3.21 or newer, Ninja, a C++17 compiler and the CUDA toolkit. Set `CUDA_ARCH` to the compute capability of the test card, for example `80` for an A100. The two MFEM builds use identical options.

```bash
set -eu
probe=$(pwd)
run=$(mktemp -d)
master=dfa8f4edb44553e1bbfab196b559d64292c1dac6
pr=16da4539e75be9a410fd6af4f717a375241ca3ce
arch=${CUDA_ARCH:-80}

build_arm() {
  local arm=$1 repo=$2 commit=$3
  git init -q "$run/$arm-src"
  git -C "$run/$arm-src" fetch -q --depth=1 "$repo" "$commit"
  git -C "$run/$arm-src" checkout -q --detach FETCH_HEAD
  test "$(git -C "$run/$arm-src" rev-parse HEAD)" = "$commit"
  cmake -S "$run/$arm-src" -B "$run/$arm-lib" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DMFEM_PRECISION=double \
    -DMFEM_USE_MPI=OFF -DMFEM_USE_OPENMP=OFF -DMFEM_USE_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$arch"
  cmake --build "$run/$arm-lib" --target mfem --parallel 4
  cmake -S "$probe" -B "$run/$arm-probe" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DMFEM_DIR="$run/$arm-lib"
  cmake --build "$run/$arm-probe" --target weakcurl --parallel 4
}

build_arm master https://github.com/mfem/mfem.git "$master"
build_arm pr https://github.com/yousizaitianqiong/mfem.git "$pr"
```

## Run on one GPU

Keep both executables on the same allocated GPU and use the same shell as above. At these revisions the expected mixed-basis result is `FAIL` with exit 2 on `master` and `PASS` with exit 0 on the PR. The commands save each numerical check before timing the matched bases. The final checks validate the mixed results independently of the timings.

```bash
unset MFEM_DEVICE MFEM_MEMORY
for arm in master pr; do
  rc=0
  "$run/$arm-probe/weakcurl" check cuda mixed 4 5 > "$run/$arm-mixed.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$run/$arm-mixed.exit"
done
python3 "$probe/paired.py" "$run/master-probe/weakcurl" "$run/pr-probe/weakcurl" \
  cuda 4 5 12 10 50 9 --pins "$master" "$pr" > "$run/matched.jsonl"
test "$(cat "$run/master-mixed.exit")" = 2
grep -E '^FA_CHECK .* nonfinite=0 .* status=FAIL[[:space:]]*$' "$run/master-mixed.log"
test "$(cat "$run/pr-mixed.exit")" = 0
grep -E '^FA_CHECK .* nonfinite=0 .* status=PASS[[:space:]]*$' "$run/pr-mixed.log"
```

Here `D=4`, `Q=5`, and the timing mesh has `12³` elements. Each process warms up with 10 calls, then records nine batches of 50 calls. The timer covers the operator calls and final device synchronization. Setup, data transfer and clearing the output take place outside each timed batch. The JSONL file contains the raw samples for `master → PR` and `PR → master`, followed by the PR/master ratio of median time per call for each order. A ratio above 1 means the PR took longer in that order.

The driver also accepts `hip` with HIP-enabled MFEM builds and `cpu` for a smoke test. CPU mode verifies the numerical and pairing checks and emits a `cpu_smoke` summary. This driver was prepared with AI assistance for the linked review.
