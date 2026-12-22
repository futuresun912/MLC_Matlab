# Multi-label classification in MATLAB

Compare seven multi-label classifiers on identical splits, inspect individual predictions and reproduce the included benchmarks. The benchmark and tests run in MATLAB or GNU Octave without extra toolboxes. The separate legacy SVM wrappers require compatible LIBSVM MATLAB bindings and are outside this benchmark.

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

Rows of `mu` and `se` give seconds, exact match, Hamming score, macro F1 and micro F1. Columns follow `info.methods`. The raw array `folds` has dimensions 5 × folds × methods. The standard error is the sample standard deviation across folds divided by the square root of the fold count. It is undefined for one fixed test split.

The [Perform script](Perform.m) saves fresh results under `runs/`. The original `results/` files are historical snapshots. [showResults.m](showResults.m) compares cluster counts on common splits.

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

## Results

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
