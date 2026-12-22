# Bundled research code

Each directory contains training and prediction sources from a fixed revision of Lu Sun's MATLAB repositories. The private subdirectories keep each implementation's helpers separate. The two profile functions have moved from upstream `benchmarks/` to their estimator directories. Source files are otherwise unmodified. Legacy wrappers, examples, bundled data and third-party binaries stay in the original repositories.

| Benchmark method | Source revision | Preset |
|---|---|---|
| PACC | [PACC 28d0790](https://github.com/futuresun912/PACC/tree/28d0790a310f467f6b4122f779264ab09a9a5760) | Conference mode, fitted logistic conditionals and joint MAP |
| PACCLDF | [PACCLDF ade484f](https://github.com/futuresun912/PACCLDF/tree/ade484fb5056e60be76c89b5149016e2acb2be7f) | Sparse extension, adaptive dependency and a direct feature fraction cap of 0.20 with at least one allowed |
| MLSF | [MLSF 5f360d0](https://github.com/futuresun912/MLSF/tree/5f360d03d634f8e65d69be00be1d998a7fb346f8) | V13 trained with a 0.50 cap per group, at least one column allowed |
| CLMLC_V13 | [CLMLC b7c807b](https://github.com/futuresun912/CLMLC/tree/b7c807b5aa29e889c4dfa6ebbd6cf4aa89cbf1b3) | Enhanced V13, up to 20 clusters, 30 projection dimensions and target group size 5 |
| oCC and EoCC | [oCC da3b780](https://github.com/futuresun912/oCC/tree/da3b78011ca054f7cf3514b56ba7fdabfb377b77) | V13 optimized chain and ensemble, soft parent feedback |

[mlc_paper](../mlc_paper.m) handles label orientation and scoped paths. Estimators retain their native preset seeds. The benchmark seed controls the outer splits. Changing a test label affects evaluation alone. The six presets do not require an external solver. The optional MLSF LIBSVM mode still needs the user-supplied bindings.

For the native API put only the chosen directory on the path. For example, from the toolbox root use the following code.

~~~matlab
d = load('data/flags.mat');
addpath(fullfile('papers','PACC'))
m = PACC_train(d.data(1:120,:),double(d.target(:,1:120)'>0));
predictedRows = PACC_predict(m,d.data(121:end,:));
rmpath(fullfile('papers','PACC'))
~~~

PACC and PACCLDF consume and return one row per example. For the three other repositories the second axis indexes examples. For citations and the shared protocol see the [main README](../README.md).
