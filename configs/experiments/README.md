# Experimental Configs

`daal4py_svd`: tests performance scalability of `daal4py.svd` algorithm

`hdbscan_scaling`: tests thread scalability of `sklearnex` `HDBSCAN` from 1 to 32 cores on the weekly `HDBSCAN` datasets.

`hdbscan_vs_cuml`: compares `sklearnex` `HDBSCAN` on Intel GPU with `cuml` `HDBSCAN` on NVIDIA GPU on the weekly `HDBSCAN` datasets.

`hdbscan_vs_hdbscan_lib`: compares `sklearnex` `HDBSCAN` on CPU and GPU with the `hdbscan` library on the weekly `HDBSCAN` datasets; its `min_samples - 1` and exact MST give the same dendrogram.

`nearest_neighbors`: tests performance of neighbors search implementations from `sklearnex`, `sklearn`, `raft`, `faiss` and `svs`.
