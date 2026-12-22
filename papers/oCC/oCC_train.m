function model = oCC_train(X,Y,opts,ensemble)
%OCC_TRAIN Train one optimized classifier chain or a sampled ensemble.
%   X is N-by-D and Y is L-by-N. Set the fourth argument to true to fit
%   EoCC. M and k are feature and parent fractions. The default SVM solves
%   regularized squared hinge loss with a regularized unit bias feature.
%   solver='ridge' uses a shared Gram matrix and ridgeThreshold (0.3).
%   calibrate=true selects final thresholds for a single ridge chain
%   on a 20% training holdout, leaving internal parent decisions unchanged.
%   enhance=true trains calibrated masked ridge chains. For continuous
%   inputs small label sets use node-specific kernel approximations.
%   v4=true with enhance=true enables new calibration. A shared full-input
%   model can be selected on binary data. Set shared=false to disable it.
%   An explicit M disables the shared predictor unless shared=true is given.
%   v5=true with enhance=true and v4=true enables shared moment reuse
%   and prevalence-sensitive calibration for large binary problems.
%   precisionGuard=false restores the V4 threshold grid and objective
%   on non-rare wide ensembles, preserving rare-label V5 calibration.
%   v6=true requires enhance, v4 and v5. It enforces shared=false.
%   v7=true also requires v6=true. Uses the same strict budgets with
%   cached binary moments, compact Newton solves and batched scoring.
%   nodeMargin=false disables V6 per-node hinge blending and its threshold grid.
%   On binary inputs V6 uses masked pilot ranking and node-local fits.
%   softParents=true requires V7. Pass each parent score clipped to
%   [0,1] to its children. Default false uses the original hard cutoff.
%   v8=true requires V7 with softParents=true. Calibrate a guarded
%   label-set bonus on the same holdout or out-of-bag predictions.
%   v9=true requires V8. Calibrate shrunk label thresholds and
%   reuse template scores during the held-out search.
%   v10=true requires V9. Accelerates binary moments, sparse scoring
%   and out-of-bag row selection without changing the tuning objective.
%   For sparse binary designs wider than 8192 sampled columns, V10
%   screens at most 1536 candidates by training-only mutual information
%   per fit. M still caps the number relative to the unscreened width.
%   v11=true requires V10. On sparse, near-singleton data use aspect-
%   ratio regularization in full chains and smoothed inverse frequency
%   scaling for subspace ensemble margins. On large continuous panels
%   use masked piecewise linear terms and validation-cost calibration.
%   equalCost=true requires V11. Give false positives and negatives
%   the same weight in the final continuous-label cutoff calibration.
%   Default false keeps the 2:3 cost ratio. No extra features are used.
%   maskCosine=true requires V11. Replace sparse scaling with a 30%
%   blend of a second ridge map on the V10 node scores. It uses
%   smoothed cosine features in exactly the same mask, on sparse binary
%   node-margin fits with at most 512 selected features. Disabled for
%   screened designs. No extra training examples are stored.
%   v12=true requires V11. Pair binary ensemble feature draws,
%   regularize label cutoffs and normalize high-count indicator
%   scores within the selected masks. The cutoffs use validation
%   rows or out-of-bag scores only when calibration is enabled.
%   v13=true requires V12. Calibrate rare labels using training-only
%   scores and use smaller masks for poorly supported responses.
%   standardize='auto' rescales severely unbalanced predictor columns.
if nargin<3, opts = struct(); end
if nargin<4, ensemble=false; end
validateattributes(ensemble,{'logical','numeric'},{'real','binary','scalar'});
defaults = struct('k',.8,'M',.8,'dim',1,'kmax',0,'alg','cos', ...
    'm',10,'per_F',.5,'per_N',.75,'seed',1,'C',1,'maxIter',40, ...
    'tol',1e-5,'standardize','auto','solver','svm','ridgeThreshold',.3,'calibrate',false, ...
    'orderBoost',0,'conditionalWeight',0,'enhance',false,'v4',false,'shared',false,'v5',false,'v6',false,'v7',false,'v8',false,'v9',false,'v10',false,'v11',false,'v12',false,'v13',false,'maskCosine',false,'equalCost',false,'softParents',false,'nodeMargin',true,'precisionGuard',true);
if ensemble, defaults.alg = 'random'; end

keys = fieldnames(defaults);
if ~isstruct(opts) || ~isscalar(opts) || ~all(ismember(fieldnames(opts),keys))
    error('oCC:Options','Specify a scalar struct with documented options.');
end
provided = fieldnames(opts);
for j=1:numel(keys)
    key = keys{j};
    if ~isfield(opts,key), opts.(key)=defaults.(key); end
    if strcmp(key,'alg')
        opts.alg = validatestring(opts.alg,{'cos','random'});
    elseif strcmp(key,'solver')
        opts.solver = validatestring(opts.solver,{'svm','ridge'});
    elseif any(strcmp(key,{'calibrate','enhance','v4','shared','v5','v6','v7','v8','v9','v10','v11','v12','v13','maskCosine','equalCost','nodeMargin','precisionGuard','softParents'}))
        validateattributes(opts.(key),{'numeric','logical'},{'real','scalar','binary'});
    elseif strcmp(key,'standardize')
        if ischar(opts.standardize) || isstring(opts.standardize)
            opts.standardize = validatestring(opts.standardize,{'auto'});
        else
            validateattributes(opts.standardize,{'numeric','logical'},{'real','scalar','binary'});
        end
    else
        validateattributes(opts.(key),{'numeric'},{'real','scalar','finite','nonnegative'});
        opts.(key) = double(opts.(key));
    end
end
for k={'m','maxIter','dim'}
    validateattributes(opts.(k{1}),{'double'},{'integer','positive'});
end
for k={'M','k','orderBoost','conditionalWeight'}
    validateattributes(opts.(k{1}),{'double'},{'<=',1});
end
for k={'per_F','per_N'}
    validateattributes(opts.(k{1}),{'double'},{'positive','<=',1});
end
validateattributes(opts.seed,{'double'},{'integer','<',2^32});
validateattributes(opts.kmax,{'double'},{'integer'});
validateattributes(opts.ridgeThreshold,{'double'},{'positive','<=',1});
validateattributes(opts.C,{'double'},{'positive'});
validateattributes(opts.tol,{'double'},{'positive','<',1});
validateattributes(X,{'numeric','logical'},{'real','2d','nonempty'});
if issparse(X)
    validateattributes(nonzeros(X),{'numeric','logical'},{'finite'});
else
    validateattributes(X,{'numeric','logical'},{'finite'});
end
validateattributes(Y,{'numeric','logical'},{'real','2d','binary','nonempty','ncols',size(X,1)});
X = double(X);
Y = full(double(Y'));
state = rng;
guard = onCleanup(@() rng(state));
rng(opts.seed,'twister');
[n,d] = size(X);
if opts.equalCost && ~opts.v11
    error('oCC:Options','equalCost requires v11=true.');
end
if opts.maskCosine && ~opts.v11
    error('oCC:Options','maskCosine requires v11=true.');
end
if opts.v13 && ~opts.v12
    error('oCC:Options','v13 requires v12=true.');
end
if opts.v12 && ~opts.v11
    error('oCC:Options','v12 requires v11=true.');
end
if opts.v11 && ~opts.v10
    error('oCC:Options','v11 requires v10=true.');
end
if opts.v10 && ~opts.v9
    error('oCC:Options','v10 requires v9=true.');
end
if opts.v9 && ~opts.v8
    error('oCC:Options','v9 requires v8=true.');
end
if opts.v8 && ~opts.softParents
    error('oCC:Options','v8 requires softParents=true.');
end
if opts.softParents && ~opts.v7
    error('oCC:Options','softParents requires v7=true.');
end
if opts.v7 && ~opts.v6
    error('oCC:Options','v7 requires v6=true.');
end
if ~opts.v6 && ~opts.nodeMargin
    error('oCC:Options','nodeMargin=false requires v6=true.');
end
if opts.v6 && (~opts.v5 || opts.shared)
    error('oCC:Options','v6 requires v5=true and shared=false.');
end
if opts.v5 && ~opts.v4
    error('oCC:Options','v5 requires v4=true and enhance=true.');
end
if opts.v4 && ~opts.enhance
    error('oCC:Options','v4 requires enhance=true.');
end
if opts.shared && ~opts.v4
    error('oCC:Options','The shared predictor requires v4=true.');
end
if opts.enhance
    if opts.v4 && ~opts.v6 && ~ismember('shared',provided)
        % With an explicit feature budget, keep strict direct masks.
        opts.shared = ~ismember('M',provided);
    end
    if ismember('solver',provided) && ~strcmp(opts.solver,'ridge')
        error('oCC:Solver','enhance requires the ridge solver.');
    end
    opts.solver = 'ridge';
    if ~ismember('calibrate',provided), opts.calibrate = true; end
    width = d;
    if ensemble, width = max(1,round(d*opts.per_F)); end
    if ~ismember('M',provided)
        if ensemble, opts.M = min(.7,160/width); else, opts.M = min(.8,240/width); end
    end
    if ~ismember('k',provided), opts.k = min(.8,24/size(Y,2)); end
    if ~ismember('orderBoost',provided), opts.orderBoost = .3; end
    if ~ensemble && ~ismember('conditionalWeight',provided), opts.conditionalWeight = .25; end
    model = occ_enhanced(X,Y,opts,logical(ensemble));
    return
end
model.dimension = d;
model.labels = size(Y,2);
model.options = opts;
model.ensemble = logical(ensemble);
model.calibration = [];
if opts.calibrate
    if ensemble || ~strcmp(opts.solver,'ridge')
        error('oCC:Calibration','Calibration requires a single ridge chain.');
    end
    if n>=30
        rule = occ_calibrate(X,Y,opts);
        model.calibration = occ_rule(rule,mean(Y,1)',all(any(Y,2)),opts.ridgeThreshold);
        rng(opts.seed,'twister');
    end
end
if ~ensemble
    model.chains = {fit_chain(X,Y,opts,1:d)};
else
    model.chains = cell(1,opts.m);
    D = max(1,round(opts.per_F*d));
    N = max(1,round(opts.per_N*n));
    for i = 1:opts.m
        features = randperm(d,D);
        rows = randperm(n,N);
        q = fit_chain(X(rows,features),Y(rows,:),opts,features);
        q.sampleCount = N;
        model.chains{i} = q;
    end
end
end

function q = fit_chain(X,Y,opts,columns)
[n,d] = size(X);
L = size(Y,2);
q.columns = columns;
q.center = [];
q.scale = [];
normalize = opts.standardize;
if ischar(normalize)
    scale = full(std(X,0,1));
    positive = scale(scale>0);
    normalize = ~isempty(positive) && max(positive)>1000*min(positive);
end
if normalize
    q.center = full(mean(X,1));
    q.scale = full(std(X,0,1));
    q.scale(q.scale==0)=1;
    X = (full(X)-q.center)./q.scale;
end
if nnz(X)<.15*numel(X), X=sparse(X); end
[order,parents,features] = occ_structure(X,Y,opts);
q.order = order(:)';
q.parents = parents;
q.features = features;
q.bias = zeros(1,L);
q.info = cell(1,L);
q.weights = cell(1,L);
q.effects = cell(1,L);
if issparse(X), Y=sparse(Y); end
if strcmp(opts.solver,'ridge')
    % A single uncentered Gram matrix is shared across all targets.
    % Extract only selected columns, center analytically and fit an
    % unpenalized intercept. No N-by-D centered copy is required.
    A = [X Y];
    mu = full(mean(A,1));
    G = full(A'*A)-n*(mu'*mu);
    G(1:size(G,1)+1:end) = G(1:size(G,1)+1:end)+1/opts.C;
end
for j=q.order
    y = full(Y(:,j));
    if all(y==y(1))
        q.features{j} = [];
        q.parents{j} = [];
        q.weights{j} = zeros(0,1);
        q.effects{j} = zeros(0,1);
        q.bias(j) = 2*y(1)-1;
        q.info{j} = struct('converged',true,'iterations',0);
        continue
    end
    f = features{j};
    a = parents{j};
    if strcmp(opts.solver,'ridge')
        id = [f d+a];
        if isempty(id)
            w = zeros(0,1);
        else
            R = chol(G(id,id));
            w = R \ (R' \ G(id,d+j));
        end
        q.bias(j) = mu(d+j)-mu(id)*w-opts.ridgeThreshold;
        q.info{j} = struct('converged',true,'iterations',0);
    else
        Z = [X(:,f) Y(:,a)];
        [w,q.bias(j),q.info{j}] = occ_svm(Z,y,opts.C,opts.maxIter,opts.tol);
    end
    q.weights{j} = reshape(w(1:numel(f)),[],1);
    q.effects{j} = reshape(w(numel(f)+1:end),[],1);
end
q.featureBudget = round(d*opts.M);
q.parentBudget = round(L*opts.k);
q.sampleCount = n;
end
