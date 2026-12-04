# Mixed-basis weak curl on an RTX 4060 Laptop GPU

The PR's FP64 device kernel agreed with full assembly for both orderings of Gauss–Lobatto (GL) and closed-uniform (CU) trial and test bases. On the baseline kernel, all 1,152 output entries exceeded the `1e-11` absolute tolerance in each mixed case. Both kernels passed both matched controls. [MFEM PR #5702](https://github.com/mfem/mfem/pull/5702)

| Trial basis | Test basis | Baseline maximum absolute error | PR maximum absolute error |
| --- | --- | ---: | ---: |
| GL | GL | 2.22e-16 | 2.22e-16 |
| GL | CU | 7.70e-02 | 4.44e-16 |
| CU | GL | 6.62e-02 | 3.19e-16 |
| CU | CU | 4.44e-16 | 4.44e-16 |

The CUDA Driver API ran the production `sm_80` kernels built with nvcc 12.8.93 from baseline `dfa8f4ed` and PR `16da4539`. The PR uses the `<4,5,true>` specialization for mixed bases and `<4,5,false>` for matched bases. Each run used eight Cartesian hexahedra, 144 element degrees of freedom per cell, a unit coefficient, and five quadrature points per direction. Each pair of kernels received the same seeded, nonconstant element vector. A second process reproduced every output byte on the same GPU. The comparison covers the device kernels. [Archived CUDA build](https://github.com/yousizaitianqiong/mfem/actions/runs/47119062862/artifacts/15724664491) · [Host dispatch](https://github.com/mfem/mfem/blob/16da4539e75be9a410fd6af4f717a375241ca3ce/fem/integ/bilininteg_mixedcurl_pa.cpp#L1407-L1435)

The reference matrix comes from MFEM CPU full assembly in the matched GL basis. The CPU library was built locally from `5e5eecef43d3`. Evaluating the CU nodal functions at the GL nodes gives the change of basis for each closed direction. The open basis is Gauss–Legendre throughout. For a trial map `T` and test map `S`, the mixed reference matrix is `S.T @ K @ T`. A separate quadrature calculation evaluated the trial field and the curl of each test function directly. Across the four cases the two references differed by at most `5.56e-16`. [Detailed results and binary hashes](checks.json)

## Recheck the output vectors

Run this Python snippet with NumPy in the directory containing `arrays.npz`. Each input row represents one element. The output columns give the maximum absolute error for the baseline and PR, followed by their counts of entries over tolerance.

```python
from itertools import product
import numpy as np

with np.load("arrays.npz", allow_pickle=False) as data:
    basis = {"GL": np.eye(144), "CU": data["uniform_to_lobatto"]}
    for trial, test in product(basis, repeat=2):
        key = f"{trial}_{test}"
        x = data["x"] @ basis[trial].T
        expected = (x @ data["element_matrix"].T) @ basis[test]
        assert expected.shape == (8, 144)
        assert np.max(np.abs(expected - data[key + "_quadrature"])) < 1e-13
        errors = [np.abs(data[key + "_" + side] - expected) for side in ("master", "candidate")]
        assert all(np.isfinite(error).all() for error in errors)
        print(key, *(error.max() for error in errors), *(np.count_nonzero(error > 1e-11) for error in errors))
```
