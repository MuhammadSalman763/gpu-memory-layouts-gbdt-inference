# gpu-memory-layouts-gbdt-inference
PDC semester project: comparing 8 GPU memory layouts (SoA/AoS, BFS/DFS, row/column-major) for XGBoost, LightGBM and CatBoost inference on the Breast Cancer Wisconsin dataset, using custom PyCUDA kernels on a Colab T4.
# GPU Memory Layouts for Gradient-Boosted Tree Inference

Breast Cancer Wisconsin (Diagnostic) | XGBoost, LightGBM, CatBoost | PyCUDA on an NVIDIA T4

Semester project for **Parallel and Distributed Computing (PDC), Section F**, University of Lahore.
Instructor: Mr. M. Ahmad Zia | Group ID: **F-11**

## Overview

Tree-ensemble inference is a data-parallel, memory-bound workload. This project studies how the **arrangement of data in GPU memory** changes the speed of predicting with gradient-boosted decision trees (GBDT).

We cleaned the Breast Cancer Wisconsin (Diagnostic) dataset, trained three GBDT models, exported every tree into flat arrays, and ran the inference on a Google Colab **Tesla T4 GPU** with custom CUDA kernels written in **PyCUDA**. The same thread-per-row kernel was run with **8 memory layouts**, and the kernel time was compared.

## Dataset

| Item | Value |
| --- | --- |
| Source | OpenML 1510, Breast Cancer Wisconsin (Diagnostic) |
| Rows | 569 |
| Feature columns | 30 (all numeric) |
| Target | binary, 1 for about 37.3% of rows |
| Missing values | none |
| Final shape after cleaning | [paste the shape printed by Step 5] |

The cleaning cell drops text/ID-like columns, one-hot encodes remaining text columns, fills missing numbers with the median, and drops constant columns. The target column is never changed or used to build features. For this dataset, these steps changed nothing, because the data was already clean and numeric.

## Models

XGBoost, LightGBM and CatBoost, each with fixed settings: **100 trees, depth 6, learning rate 0.1**. Each tree is exported to flat arrays (feature, threshold, left child, right child, leaf value) and checked against the original library predictions.

## How inference works on the GPU

- To predict one row, a thread starts at the root of a tree, compares a feature with the node threshold, moves to the left or right child, and repeats until it reaches a leaf. The thread adds the leaf values of all 100 trees.
- Rows are independent, so **one GPU thread handles one row** (data parallelism).
- Threads run in warps of 32 on the T4's 40 streaming multiprocessors. Rows in the same warp can take different paths through a tree, which causes **warp divergence**.
- Tree inference does little arithmetic per node but reads memory at every node, so it is **memory-bound**. Fewer and coalesced memory reads make it faster.

## The 8 memory layouts

Layout names read `node layout - node order - input layout`, for example `aos-dfs-cm`.

| Choice | Option A | Option B |
| --- | --- | --- |
| Node layout | **SoA**: separate arrays for feature, threshold, children, value (several reads per node) | **AoS**: one packed 16-byte record per node (one read per node) |
| Node order | **BFS**: level by level | **DFS**: pre-order, a child sits next to its parent |
| Input layout | **Row-major (rm)**: one row's features together | **Column-major (cm)**: one feature of all rows together, so neighbouring threads read neighbouring addresses (coalesced) |

The plain baseline is `soa-bfs-rm`.

## Results

Kernel time only (batch sizes 4,096 / 65,536 / 262,144 rows), as printed in the notebook's results summary:

| Batch size | Fastest layout | Slowest layout | Ratio |
| --- | --- | --- | --- |
| 4,096 | aos-dfs-rm (0.111 ms) | soa-bfs-rm (0.163 ms) | 1.46x |
| 65,536 | aos-dfs-cm (0.309 ms) | aos-bfs-rm (0.950 ms) | 3.07x |
| 262,144 | aos-dfs-cm (1.091 ms) | soa-dfs-rm (2.492 ms) | 2.28x |

- The fastest layout at every batch size used **AoS nodes and DFS order**, and column-major input was fastest at the two larger batches.
- The gap between the best and worst layout was largest at 65,536 rows.
- Speed-up of `aos-dfs-cm` over the plain `soa-bfs-rm` at the largest batch: [read from Graph 2].
- All GPU outputs matched the library predictions (see the notebook output).

Graphs: [add the two graph images here, for example `results/graph1_kernel_time.png` and `results/graph2_speedup.png`]

## PDC concepts covered

Data parallelism, SIMT and warps, thread blocks and grids, memory coalescing, warp divergence, occupancy, host-to-device transfer cost, latency vs throughput, Amdahl's law, speed-up. This is a **parallel** (single machine, single GPU) project, not a distributed one.

## Repository contents

```
.
├── PDC_Project_Breast_Cancer_Wisconsin.ipynb   # final notebook with all outputs
├── report/                      # graphs and result files from the run
└── README.md
```

## How to run

1. Open [Google Colab](https://colab.research.google.com), choose **File > Upload notebook**, and upload `PDC_Project_Health_II.ipynb`.
2. Set **Runtime > Change runtime type > T4 GPU**.
3. Run the cells in order (hardware check, install, project code, group and dataset, cleaning, data gate, training, tree export check, GPU experiment, graphs, findings, final log).
4. The dataset is downloaded automatically, and results are saved to Google Drive.

A GPU runtime is required. Colab free-tier T4 availability can vary.

## Team

| Name |  |
| --- | --- |
| Muhammad Salman |  
| Wali Ahmad | 
| Muhammad Abdullah |

## Acknowledgements

The project notebook, framework and experiment design were provided by Mr. M. Ahmad Zia for the PDC course. Our own work is the data cleaning, the running and verification of the experiment, the analysis of the results, and the written findings.
