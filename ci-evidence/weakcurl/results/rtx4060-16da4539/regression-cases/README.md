# H(curl) weak-curl regression on an RTX 4060 Laptop GPU

With the eight combinations in `MixedVectorWeakCurl PA preserves trial closed basis`, the archived CUDA kernels agreed with CPU full assembly in **6/8 cases on `dfa8f4ed` and 8/8 on `16da4539`** at the test's `1e-11` absolute tolerance. The baseline exceeded tolerance only for `(y,0,0)` with different trial and test closed bases. Each direction had 64 of 144 local degrees of freedom above tolerance. The largest PR error over all 1,152 entries was `2.65e-16`. [Eight case results](metrics.csv)

| Trial → test closed basis, linear field | Baseline maximum absolute error | PR maximum absolute error |
| --- | ---: | ---: |
| Gauss–Lobatto → closed-uniform | `9.6086471e-3` | `8.6736174e-17` |
| Closed-uniform → Gauss–Lobatto | `9.8242287e-3` | `8.3266727e-17` |

Both mixed-basis cases with `(1,0,0)` passed on both revisions. The four matched-basis cases produced byte-identical local output vectors across revisions.

## Execution

MFEM projected each field with `GridFunction::ProjectCoefficient` on one unit hexahedron. Both order-three Nédélec spaces used Gauss–Legendre open bases. The weak-curl integrator had coefficient 1 and the order-eight cube integration rule (five points per direction). The CPU reference came from `MixedBilinearForm::Assemble()` followed by `Mult`, using a local FP64 build at `5e5eecef43d3`. [Regression setup](https://github.com/mfem/mfem/blob/16da4539e75be9a410fd6af4f717a375241ca3ce/tests/unit/fem/test_mixed_pa_basis.cpp#L102-L137) · [Parameters and tolerance](https://github.com/mfem/mfem/blob/16da4539e75be9a410fd6af4f717a375241ca3ce/tests/unit/fem/test_mixed_pa_basis.cpp#L199-L211)

The CUDA Driver API launched each archived FP64 `sm_80` device kernel directly on an RTX 4060 Laptop GPU (SM 8.9, driver 566.26). Each launch used one block of `5 × 5 × 5` threads. MFEM's test-space `ElementRestriction::MultTranspose` on the CPU mapped the GPU element output into the local finite-element vector before comparison. A second run repeated the projection, GPU launches and restriction in a fresh output directory. The GPU output vectors for all eight cases matched their first-run bytes for each revision. The full CUDA Catch executable was outside this run. [Kernel build artifact](https://github.com/yousizaitianqiong/mfem/actions/runs/47119062862/artifacts/15724664491)

## Recalculate the errors

Download `metrics.csv` and `vectors.zip` into one directory. The Python standard library can recalculate the maximum absolute errors and counts above tolerance from the saved local vectors. [CSV](metrics.csv) · [Raw vectors and matrices](vectors.zip)

```python
import csv
import math
import struct
from zipfile import ZipFile

with open("metrics.csv", newline="", encoding="utf-8") as report, ZipFile("vectors.zip") as data:
    for row in csv.DictReader(report):
        case = row["case"]
        reference = struct.unpack("<144d", data.read(f"{case}/fa_L.f64"))
        for arm, column in (("master", "master"), ("pr", "PR")):
            output = struct.unpack("<144d", data.read(f"{case}/{arm}_L.f64"))
            errors = [abs(a - b) for a, b in zip(output, reference)]
            assert all(math.isfinite(value) for value in errors)
            maximum = max(errors)
            count = sum(value > 1e-11 for value in errors)
            assert maximum == float(row[f"{column}_Linf"])
            assert count == int(row[f"{column}_bad_of_144"])
            print(case, arm, maximum, count)
```

Each case directory contains the projected input, basis tables, quadrature data, signed restriction maps, and both element (`E`) and local (`L`) output vectors. `matrices/<trial>-<test>.f64` holds the 144 × 144 full-assembly matrix in column-major order for each basis pair. `.f64` stores little-endian doubles and `.i32` stores little-endian signed integers. Map entry `j >= 0` selects `+L[j]`. A negative entry selects `-L[-1-j]`.
