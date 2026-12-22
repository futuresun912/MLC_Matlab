# Multi-label classification in MATLAB

Compare fourteen multi-label classifiers on identical splits, inspect individual predictions and reproduce the included benchmarks. The benchmark and tests run in MATLAB or GNU Octave without extra toolboxes. The separate legacy SVM wrappers require compatible LIBSVM MATLAB bindings and are outside this benchmark.

## Quick start

Run from the repository root.

```matlab
addpath('tests')
test_mlc()
[mu,se,folds,info] = mlc_benchmark('scene');
```

The default experiment uses the first five methods below, five folds, seed 1, five clusters and a label retention ratio of 0.8. It samples at most 6,000 examples per dataset. Set `maxRows` to `Inf` for full coverage.

| Method | Learner |
|---|---|
| `CC` | Ridge classifier chain with a random label order |
| `CBMLC` | Feature clustering with one local CC per cluster |
| `CC_DR` | Regularized OPLS projection followed by CC |
| `CPLST` | Conditional principal label space transformation with a chain over the latent coordinates |
| `CLMLC` | OPLS and PCA followed by local chains over groups of labels |
| `BR` | Independent ridge regressions with a shared factorization |
| `KernelBR` | Nonlinear binary relevance with a threshold calibrated on training responses |
| `ShrinkCLMLC` | Shrink local ridge scores toward one global model |
| `PACC`, `PACCLDF` | Polytree chains, with optional label-dependent features in PACCLDF |
| `MLSF` | Meta-label-specific features and masked chains |
| `CLMLC_V13` | Enhanced version from the standalone CLMLC repository |
| `oCC`, `EoCC` | Optimized chain and ensemble with soft parent responses |

Rows of `mu` and `se` give seconds, exact match, Hamming score, macro F1 and micro F1. Columns follow `info.methods`. The raw array `folds` has dimensions 5 × folds × methods. The standard error is the sample standard deviation across folds divided by the square root of the fold count. It is undefined for one fixed test split.

The [Perform script](Perform.m) saves fresh results under `runs/`. The original `results/` files are historical snapshots. [showResults.m](showResults.m) compares cluster counts on common splits.

## Bundled paper implementations

The [source map and settings](papers/README.md) identify the five exact source revisions and the extensions used. Training, prediction and model reuse run offline. The six new presets use only training data. Existing method names and seeds are preserved. In particular, `CLMLC` still calls the original toolbox implementation.

~~~matlab
o = struct('seed',17,'maxRows',Inf,'verbose',false);
o.methods = {'PACC','PACCLDF','MLSF','CLMLC_V13','oCC','EoCC'};
[mu,se,folds,info] = mlc_benchmark('flags',o);
d = load('data/flags.mat');
X = d.data(1:120,:); Y = double(d.target(:,1:120)>0);
[H,model] = mlc_paper('MLSF',X,Y,d.data(121:135,:));
next = mlc_paper(model,d.data(136:end,:));
disp(model.native.sparsity)
~~~

[mlc_paper](mlc_paper.m) takes N-by-D features and **L-by-N binary labels**. It transposes the two polytree interfaces internally. Supplying a fifth argument replaces the native preset, for example `mlc_paper('PACC',X,Y,T,struct('mode','enhanced'))`. Use the repository root on the path. Avoid recursively adding separate copies of the paper repositories.

### New results

All six presets used the same seven datasets as the original-code comparison below. CAL500, Emotions, Enron, Flags, Scene and Yeast used five folds each. Image kept its predefined 400/200 split. Each metric is averaged within each dataset, then across datasets. All methods used the same held-out rows and no sampling cap.

| Method | Exact match | Hamming score | Macro-F1 | Micro-F1 |
|---|---:|---:|---:|---:|
| PACC | 0.24081 | 0.82047 | 0.45253 | 0.58412 |
| PACCLDF | 0.28388 | 0.82703 | 0.50378 | 0.64340 |
| MLSF | 0.30188 | 0.84039 | 0.49526 | 0.63448 |
| CLMLC_V13 | 0.30864 | 0.83670 | 0.50018 | 0.63544 |
| oCC | 0.31225 | 0.84137 | 0.49671 | 0.63814 |
| EoCC | 0.30873 | 0.84667 | 0.50133 | 0.65351 |
| CLMLC | 0.27690 | 0.81932 | 0.45199 | 0.58068 |
| ShrinkCLMLC | 0.26287 | 0.82105 | 0.47681 | 0.62791 |
| KernelBR | 0.26520 | 0.82933 | 0.52761 | 0.66234 |

On all 17 datasets the following three methods used the same 81 test splits.

| Method | Exact match | Hamming score | Macro-F1 | Micro-F1 |
|---|---:|---:|---:|---:|
| CLMLC | 0.25470 | 0.90211 | 0.30816 | 0.49148 |
| ShrinkCLMLC | 0.24946 | 0.90332 | 0.34540 | 0.57353 |
| KernelBR | 0.25135 | 0.90640 | 0.39112 | 0.59601 |

`ShrinkCLMLC` increased both F1 metrics over toolbox CLMLC on 16 datasets, with lower mean exact match and extra training cost. It combines global and cluster-specific ridge models after OPLS and PCA. For a cluster with n rows and p regressors including the intercept, its local weight is n/(n+2p). A training holdout refits the projection and tunes the mean of Micro-F1 and exact match. This is a new variant distinct from the CLMLC paper.

`KernelBR` reuses up to 64 MiB of whitened training features, combines triangular solves for remaining blocks and folds whitening into the test weights. When enforcing a nonempty decision only observed labels can win. On these 81 splits, all 28,706,875 label decisions matched [the preceding release](https://github.com/futuresun912/MLC_Matlab/tree/5bcbd9c2d51135eb72ed73f8e69b868f30b0d3c4).

[Current fold results](tests/extended_results.csv) contain 348 measurements from GNU Octave 9.4.0 with one OpenBLAS thread per worker. Timings include training and prediction on a shared host. In a separate paired comparison of KernelBR on fold 1 of every dataset (alternating execution order, diagnostics enabled), total times were 31.75 s before and 23.35 s after the change. These common-split experiments do not reproduce the papers' full dataset protocols. Recreate the two panels as follows.

~~~matlab
addpath('tests')
bench = {'CAL500','emotions','enron','flags','image','scene','yeast'};
methods = {'PACC','PACCLDF','MLSF','CLMLC_V13','oCC','EoCC'};
benchmark_mlc('papers.csv',bench,methods)
benchmark_mlc('additional.csv',[],{'KernelBR','ShrinkCLMLC'})
~~~

## Data and reproduction

```matlab
names = {'CAL500','bibtex','corel16k1','corel16k2','corel5k','delicious', ...
         'emotions','enron','flags','genbase','image','languagelog', ...
         'mediamill','medical','scene','tmc2007','yeast'};
o = struct('seed',17,'maxRows',Inf,'verbose',false);
o.methods = {'CC','CBMLC','CC_DR','CPLST','CLMLC','BR','KernelBR'};
for i = 1:numel(names)
    [means{i},errors{i},raw{i}] = mlc_benchmark(names{i},o);
end
o.storePredictions = true;
[mu,se,folds,info] = mlc_benchmark('scene',o);
H = info.predictions{1};     % CC, one column per selected example
```

- The 19 bundled MAT files represent 17 distinct datasets. The pairs `corel5k` / `corel5k-sparse` and `tmc2007` / `tmc2007-500` contain identical feature and target values. Each pair is counted once.
- Supply a dataset name, a MAT file path or a struct. Use `data` of size N × D and `target` of size L × N. The runner converts logical, 0/1 or −1/+1 labels to 0/1. Use 0/1 for direct classification calls.
- For a predefined split supply `train_data`, `train_target`, `test_data` and `test_target`. The runner preserves the split regardless of the sampling cap. The bundled `image` split uses 400 training and 200 test examples. Only columns with `info.fold == 1` contain test predictions for this split.
- Otherwise, a seeded shuffle balances fold sizes. `info.rows` maps columns to the original examples. `info.fold` and `info.seeds` record the split and per-method random seeds. Changing method order preserves each method's stream. The runner restores the caller's random state and search path. MATLAB and Octave random streams can differ.
- Exact match requires every label on an example to be correct. Hamming score is the fraction of correct label decisions. Macro F1 averages positive-class F1 equally over labels. Micro F1 pools counts first. Zero denominators contribute zero. All four scores are higher when predictions improve.

## Original seven-method benchmark

Each task contributes equally after averaging its folds. Seconds sum all training and prediction calls per method. We used all available rows, yielding 139,645 test decisions per method at the example level. Each method used the same folds.

| Method | Seconds | Exact match | Hamming score | Macro F1 | Micro F1 |
|---|---:|---:|---:|---:|---:|
| CC | 18.48 | 0.24238 | 0.89624 | 0.31547 | 0.48080 |
| CBMLC | 55.52 | 0.22695 | 0.89079 | 0.32473 | 0.48756 |
| CC_DR | 38.13 | 0.24713 | 0.90225 | 0.30867 | 0.48074 |
| CPLST | 42.92 | 0.20932 | 0.89694 | 0.30847 | 0.47228 |
| CLMLC | 64.35 | 0.25470 | 0.90211 | 0.30816 | 0.49148 |
| BR | 15.11 | 0.21883 | 0.90020 | 0.31419 | 0.48123 |
| KernelBR | 146.70 | 0.25135 | 0.90640 | 0.39112 | 0.59601 |

CLMLC has the highest mean exact match. The optional KernelBR has the highest mean Hamming score, macro F1 and micro F1 at higher computational cost. These rankings describe the bundled datasets. No model was selected on a test fold. To write a new fold table run `addpath('tests'); benchmark_mlc('my_results.csv')`.

See [benchmark results](tests/benchmark_results.csv) for the recorded measurements. The reference runs used GNU Octave 9.4.0 and single-threaded BLAS. The full experiment uses the 17 datasets above and 81 test folds, including the predefined split.

### Comparison with the original implementation

We reran [revision 23b28c2](https://github.com/futuresun912/MLC_Matlab/tree/23b28c2d93fed9125a1b094b3b4b9cbf27f15795) on CAL500, emotions, enron, flags, image, scene and yeast with the same folds and method seeds. The harness used `randperm(n,k)` to supply the legacy `randsample(n,k)` operation. Entries show **original → current**. Scores average the folds within each dataset, then weight all seven datasets equally. Seconds sum training and prediction across the 31 folds, excluding evaluation and file I/O.

| Method | Seconds | Exact match | Hamming score | Macro F1 | Micro F1 |
|---|---:|---:|---:|---:|---:|
| CC | 43.43 → 0.79 | .2556 → .2556 | .8143 → .8143 | .4391 → .4391 | .5624 → .5624 |
| CBMLC | 84.24 → 2.19 | .2199 → .2183 | .7927 → .7920 | .4368 → .4360 | .5435 → .5424 |
| CC_DR | 9.14 → 1.37 | .2678 → .2638 | .8231 → .8209 | .4341 → .4438 | .5833 → .5759 |
| CPLST | 38.80 → 1.70 | .1844 → .1943 | .8004 → .8140 | .4224 → .4265 | .5431 → .5522 |
| CLMLC | 13.52 → 2.93 | .2806 → .2769 | .8230 → .8193 | .4510 → .4520 | .5917 → .5807 |
| BR | 0.77 | .2075 | .8229 | .4343 | .5620 |
| KernelBR | 11.92 | .2652 | .8293 | .5276 | .6623 |

BR and KernelBR have current measurements only. CC reproduced all **231,750** original label decisions. The other methods include behavioral fixes that can change scores in either direction. KernelBR obtained the best F1 scores here, while CLMLC obtained the highest current exact match. These timings depend on hardware and concurrent load. The legacy CPLST results include 5,104 nonbinary outputs and should be interpreted as a diagnostic of the old code.

## Implementation notes

- [CCridge](method/ProTrans/CCridge.m) shares a primal or dual ridge solve across labels, then factors the residual label system. The default penalty of 0.1 includes the intercept. `CCridge(X,Y,Xt,order,lambda)` accepts an explicit permutation. It preserves the original rounded intermediate feedback and returns binary decisions plus raw scores, both L × Nt.
- [CBMLC](method/ClustBased/CBMLC.m) consumes consistent random draws for built-in local models even when a query batch skips a cluster. Adding unrelated queries no longer shifts later chain orders. Labels absent from a cluster's training responses receive zero local scores.
- [OPLS](method/FSDR/DRwrapper.m) uses the intended centered feature–label cross-covariance. The earlier `opls` option fell through to CCA. The shared two-stage solver uses ridge 1 and up to 50 directions. [CPLST](method/LSDR/CPLST.m) applies the ridge projection directly, keeps real latent scores and thresholds the decoded labels at 0.5.
- [KernelBR](method/ProTrans/KernelBR.m) uses up to 768 training landmarks and ridge 0.18. It selects one threshold by maximizing training micro F1 over 0.05 to 0.55 in steps of 0.025, preferring the higher threshold on ties. The leave-one-response-out calculation holds the training feature map fixed and scores cutoffs before the final support rules. Constant training labels keep their training value. If every training example has a positive label, an empty prediction receives its highest-scoring label. Scores are unbounded regression outputs.

[Tests](tests/test_mlc.m) check direct ridge refits, projections, binary decoding, metrics, query batching and threshold calibration. The [CI workflow](.github/workflows/verify.yml) runs these tests and a small benchmark in MATLAB and Octave.

## Citing these methods

Please cite the corresponding papers when using a method.

~~~bibtex
@inproceedings{SunKudo2015PACC,
  author    = {Lu Sun and Mineichi Kudo},
  title     = {Polytree-Augmented Classifier Chains for Multi-Label Classification},
  booktitle = {Proceedings of the Twenty-Fourth International Joint Conference on Artificial Intelligence},
  series    = {IJCAI 2015},
  pages     = {3834--3840},
  year      = {2015},
  address   = {Buenos Aires, Argentina},
  url       = {https://ijcai.org/proceedings/2015/539}
}

@article{sun2019paccldf,
  author  = {Sun, Lu and Kudo, Mineichi},
  title   = {Multi-label classification by polytree-augmented classifier chains with label-dependent features},
  journal = {Pattern Analysis and Applications},
  year    = {2019},
  volume  = {22},
  number  = {3},
  pages   = {1029--1049},
  doi     = {10.1007/s10044-018-0711-6},
  url     = {https://doi.org/10.1007/s10044-018-0711-6}
}

@inproceedings{sun2016mlsf,
  author    = {Sun, Lu and Kudo, Mineichi and Kimura, Keigo},
  title     = {Multi-Label Classification with Meta-Label-Specific Features},
  booktitle = {2016 23rd International Conference on Pattern Recognition ({ICPR})},
  year      = {2016},
  pages     = {1612--1617},
  publisher = {IEEE},
  address   = {Cancun, Mexico},
  doi       = {10.1109/ICPR.2016.7899867},
  url       = {https://doi.org/10.1109/ICPR.2016.7899867}
}

@inproceedings{sun2016clmlc,
  author    = {Sun, Lu and Kudo, Mineichi and Kimura, Keigo},
  title     = {A Scalable Clustering-Based Local Multi-Label Classification Method},
  booktitle = {Proceedings of the 22nd European Conference on Artificial Intelligence ({ECAI} 2016)},
  series    = {Frontiers in Artificial Intelligence and Applications},
  volume    = {285},
  publisher = {IOS Press},
  year      = {2016},
  pages     = {261--268},
  doi       = {10.3233/978-1-61499-672-9-261},
  url       = {https://doi.org/10.3233/978-1-61499-672-9-261}
}

@article{sun2018occ,
  author  = {Sun, Lu and Kudo, Mineichi},
  title   = {Optimization of classifier chains via conditional likelihood maximization},
  journal = {Pattern Recognition},
  volume  = {74},
  pages   = {503--517},
  year    = {2018},
  doi     = {10.1016/j.patcog.2017.09.034},
  url     = {https://doi.org/10.1016/j.patcog.2017.09.034}
}
~~~
