# Matched-basis weak curl on an RTX 4060 Laptop GPU

These measurements compare the device kernel from MFEM master `dfa8f4ed` with the kernel from PR #5702 `16da4539`. Two sessions on the same GPU gave paired median differences of +0.31% and -0.10%. The change in timing was smaller than the variation between pairs on this shared Windows WDDM device. [MFEM review question](https://github.com/mfem/mfem/pull/5702#discussion_r4784507406)

| Session | Master median (ms/launch) | PR median (ms/launch) | Median paired PR/master | Paired interquartile range |
| --- | ---: | ---: | ---: | ---: |
| 1 | 7.232 | 7.247 | 1.00313 | 0.99919 to 1.00545 |
| 2 | 7.206 | 7.221 | 0.99897 | 0.98891 to 1.00953 |

Each row in the CSV is one pair. Divide each CUDA-event duration by 12 for milliseconds per launch. For the paired statistic, divide the PR duration by the master duration within each row, then take the median of the 12 ratios in one session. `AB` means master ran first and `BA` means the PR ran first. Both sessions alternated the order, with six pairs each way. [Raw CUDA-event durations](samples.csv)

## Workload and timing

The case used FP64, matching order-3 Nédélec bases, `D1D=4`, `Q1D=5`, a scalar coefficient of 1 and 1,728 Cartesian hexahedra. Both revisions used the same input buffers. The original `sm_80` binaries from the two production translation units ran directly on an SM 8.9 GPU with driver 566.26. Each launch used one block of 125 threads per element. [Build and disassembly](https://github.com/yousizaitianqiong/mfem/actions/runs/47119062862/job/144297869405) · [Source and input identifiers](checks.json)

Both kernels received eight warmup launches. For each measured batch, the driver cleared the output, recorded a CUDA event, issued 12 kernel launches, recorded the stop event and copied the output to a separate device buffer. All operations used one CUDA stream. Inputs were already on the device. The measurement covers device execution. Application-level `AddMultPA` timing has a separate driver. [C++ comparison driver](https://github.com/yousizaitianqiong/mfem/tree/eb039e3f1cb852352667b086cd82765d25a8469e/ci-evidence/weakcurl)

## Numerical checks

The two revisions produced bitwise-identical output at each tested launch count in both sessions. For each of the 48 timed batches, dividing the accumulated output by 12 yielded 248,832 finite entries. The largest absolute difference from the MFEM FP64 full-assembly reference was `5.55e-16`. On eight elements a single launch differed by at most `2.22e-16`. The reference was also checked by CPU partial assembly and independent tensor-product quadrature. [Numerical errors and output digests](checks.json)
