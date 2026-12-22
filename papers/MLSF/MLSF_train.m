function model = MLSF_train(X,Y,opts)
%MLSF_TRAIN Fit sparse meta-label classifier chains. X is N-by-D, Y is L-by-N.
%   The original options size, epsilon, alpha, gamma and rho are supported.
%   maxFeatureFraction caps the direct features of each group (default 0.5).
%   classifier='ridge' fits shared ridge chains with inner calibration.
%   classifier='libsvm' requests externally installed linear LIBSVM chains.
%   enhance=true uses cached sparse fits and risk-aware calibration.
%   v4=true with enhance=true enables the V4 training-only rule.
%   v5=true with enhance=true enables V4 with faster equivalent computation.
%   v6=true with enhance=true enables masked direct counts and
%   validation-guarded prevalence anchors for sparse binary tasks.
%   v6Tail=false disables just the added V6 wide-label threshold candidate.
%   v7=true with enhance=true defaults to v6Tail=false and selects
%   faster masked Gram, hinge update and calibration implementations.
%   conditionalRank=true also ranks nonzero group entries using a
%   label-wise ridge fit when a primal factor is available (V7 or later).
%   v8=true adds validation-supported label thresholds to V7's conditional
%   ranking. It requires enhance=true, v6Tail=false and zero coverageWeight.
%   v9=true extends V8 with conservative false-positive pruning.
%   v10=true enables V9 with sparse-product reuse and Gram tiling.
%   rankCalibration=true with v10=true fits separate ranking scores on
%   the inner holdout. Request these via output three of MLSF_predict.
%   Compact binary supports can invoke built-in linear hinge chains.
%   textLinear=true uses a log-weighted linear chain for real, nonnegative
%   text features. Normalization uses only the selected columns per group.
%   v11=true implies V10 and defaults to calibrated ranking. It selects
%   masked likelihood evidence and the optional set decoder on training
%   rows. For weighted text it also changes the group feature scaling.
%   v12=true extends V11 with a holdout-guarded alternative for sparse
%   binary inputs with low recall. It shares the selected direct masks.
%   v13=true extends V12. Small, continuous, single-group designs use
%   pooled label correlations and more strongly regularized landmarks.
%   The V13 binary branches reuse joint training counts. Only an
%   inner holdout may enable an extra projection or a lower threshold.
%   Set maxFeatureFraction=1 to use all nonzero Lasso coefficients.
if nargin < 3, opts = struct(); end
defaults = struct('size',10,'epsilon',.01,'alpha',.8,'gamma',.01,'rho',1, ...
    'seed',1,'maxFeatureFraction',.5,'maxIter',2000,'classifier','ridge', ...
    'calibrate',true,'kernelLimit',256,'setCorrection',true,'coverageWeight',0,'enhance',false,'tailCalibration',false, ...
    'v4',false,'v5',false,'v6',false,'v6Tail',true,'v7',false,'conditionalRank',false,'v8',false,'v9',false,'v10',false,'v11',false,'v12',false,'v13',false,'rankCalibration',false,'textLinear',false);
keys = fieldnames(defaults);
if ~isstruct(opts) || ~isscalar(opts) || ~all(ismember(fieldnames(opts),keys))
    error('MLSF:Options','Use a scalar options struct with documented fields.');
end
rankGiven = isfield(opts,'conditionalRank');
calibrationGiven = isfield(opts,'rankCalibration');
tailGiven = isfield(opts,'v6Tail');
for j=1:numel(keys)
    k = keys{j};
    if ~isfield(opts,k), opts.(k) = defaults.(k); end
    if strcmp(k,'classifier')
        opts.classifier = validatestring(opts.classifier,{'ridge','libsvm'});
    elseif any(strcmp(k,{'calibrate','setCorrection','enhance','tailCalibration','v4','v5','v6','v6Tail','v7','conditionalRank','v8','v9','v10','v11','v12','v13','rankCalibration','textLinear'}))
        validateattributes(opts.(k),{'logical','numeric'},{'scalar','real','binary'});
    else
        validateattributes(opts.(k),{'numeric'},{'scalar','real','finite','nonnegative'});
        opts.(k) = double(opts.(k));
    end
end
for k={'size','maxIter','kernelLimit'}
    validateattributes(opts.(k{1}),{'double'},{'integer','positive'});
end
validateattributes(opts.seed,{'double'},{'integer','<',2^32});
validateattributes(opts.rho,{'double'},{'positive'});
validateattributes(opts.coverageWeight,{'numeric'},{'scalar','real','finite','>=',0,'<=',1});
validateattributes(opts.alpha,{'double'},{'<=',1});
validateattributes(opts.epsilon,{'double'},{'<=',1});
validateattributes(opts.maxFeatureFraction,{'double'},{'positive','<=',1});
validateattributes(X,{'numeric','logical'},{'2d','real','nonempty'});
if issparse(X)
    % Implicit entries are zero. Avoid materializing a dense finite mask.
    validateattributes(nonzeros(X),{'numeric','logical'},{'finite'});
else
    validateattributes(X,{'numeric','logical'},{'finite'});
end
validateattributes(Y,{'numeric','logical'},{'2d','real','binary','nonempty','ncols',size(X,1)});
if opts.v13, opts.v12=true; end
if opts.v12, opts.v11=true; end
if opts.v11
    opts.v10=true;
    if ~calibrationGiven, opts.rankCalibration=true; end
end
if opts.textLinear && ~opts.v10
    error('MLSF:Options','textLinear requires V10.');
end
if opts.rankCalibration && ~opts.v10
    error('MLSF:Options','rankCalibration requires v10=true.');
end
if opts.v10, opts.v9 = true; end
if opts.v9, opts.v8 = true; end
if opts.v8
    if (tailGiven && opts.v6Tail) || (rankGiven && ~opts.conditionalRank)
        error('MLSF:Options','V8 through V13 require conditionalRank=true and v6Tail=false.');
    end
    opts.v7 = true;
    opts.conditionalRank = true;
end
if opts.v7
    opts.v6 = true;
    if ~tailGiven, opts.v6Tail = false; end
end
if opts.conditionalRank && (~opts.v7 || opts.coverageWeight>0)
    error('MLSF:Options','conditionalRank requires v7=true and coverageWeight=0.');
end
if ~opts.v6 && ~opts.v6Tail
    error('MLSF:Options','v6Tail=false requires v6=true.');
end
if opts.v6, opts.v5 = true; end
if opts.v5, opts.v4 = true; end
if opts.v4, opts.tailCalibration = true; end
if opts.tailCalibration && ~opts.enhance
    error('MLSF:Options','tailCalibration, v4, v5, v6, v7, v8, v9, v10, v11, v12 and v13 require enhance=true.');
end
X = double(X);
if opts.textLinear && any(nonzeros(X)<0)
    error('MLSF:Text','Text weights must be nonnegative.');
end
if opts.enhance && strcmp(opts.classifier,'libsvm')
    error('MLSF:Options','enhance requires the ridge classifier.');
end
if opts.enhance && nnz(X)<.15*numel(X), X = sparse(X); end
Y = full(double(Y));
n = size(X,1);
state = rng;
cleanup = onCleanup(@() rng(state));
rng(opts.seed,'twister');
cal = struct('threshold',.5,'exponent',0,'mix',1,'validationRows',0,'bonus',0);
innerSolver = [];
ranking = [];
decision = [];
if strcmp(opts.classifier,'libsvm')
    if ~exist('svmtrain','file') || ~exist('svmpredict','file')
        error('MLSF:MissingLibsvm','Add the LIBSVM MATLAB interface to your path or choose ridge.');
    end
    opts.calibrate = false;
elseif opts.calibrate && n>=30
    % Refit grouping, masks, normalization and chains without validation rows.
    order = randperm(n);
    cut = max(1,round(.2*n));
    v = order(1:cut);
    t = order(cut+1:end);
    inner = fit_model(X(t,:),Y(:,t),opts,n);
    cachedLogits = [];
    selected = [];
    skipped = isfield(inner.solver,'skippedInnerHinge');
    if ~skipped, [a,b] = mlsf_scores(inner,X(v,:)); end
    if skipped || (opts.enhance && all(cellfun(@(q) isfield(q,'hinge'),inner.groups)))
        cal.validationRows = numel(v);
        cal.allowEmpty = true;
        if ~skipped && opts.v13 && cut>=30 && n<=1024
            % Raw-count ridge on the compact support can recover rare
            % positives suppressed by a hard hinge decision.
            check=mlsf_direct_v6(inner,X(t,:),Y(:,t),.2);
            candidate=mlsf_blend_v6(check,X(v,:),a);
            trial=cal;
            trial.directV6=true;
            trial.threshold=.425;
            trial.exponent=.3;
            trial.hingeCounts=true;
            truth=logical(Y(:,v));
            pos=sum(truth,2);
            ref=mlsf_calibration_metrics(mlsf_decide(inner,a,cal),truth,pos);
            alt=mlsf_calibration_metrics(mlsf_decide(inner,candidate,trial),truth,pos);
            if all(alt([1 3 4])>=ref([1 3 4])) && alt(2)<=ref(2)
                cal=trial;
                selected=candidate;
            end
            clear check candidate
        end
    elseif opts.enhance
        if opts.v5
            cal = mlsf_rule_v5(inner,a,b,Y(:,v));
        else
            cal = mlsf_rule_v3(inner,a,b,Y(:,v));
        end
        % Tail calibration targets binary inputs with multiple labels per row.
        if opts.tailCalibration && sum(inner.prior)>=2 && nnz(X(t,:))==nnz(X(t,:)==1)
            cal = mlsf_tail(inner,a,b,Y(:,v),cal);
            if opts.v4
                [cal,selected] = mlsf_v4_select(inner,X(t,:),Y(:,t),X(v,:),Y(:,v), ...
                    a+cal.mix*(b-a),cal,n);
            end
        end
        if opts.v6
            [cal,direct] = mlsf_v6_select(inner,X(t,:),Y(:,t),X(v,:),Y(:,v),a,b,cal,n);
            if ~isempty(direct), selected = direct; end
        end
        if opts.v8
            S = a+cal.mix*(b-a);
            [cal,validation,count] = mlsf_calibrate_v8(inner,S,Y(:,v),cal);
            if opts.v9
                cal = mlsf_calibrate_v9(inner,S,Y(:,v),cal,validation,count);
            end
            if opts.v13 && isfield(inner.groups{1},'smooth')
                % A small holdout can overfit an exhaustive threshold grid.
                % Retain the pooled rule if the anchor costs much accuracy.
                trial=struct('threshold',.425,'exponent',0,'mix',0,'bonus',.06*double(~isempty(inner.support)), ...
                    'validationRows',cut,'allowEmpty',false);
                truth=logical(Y(:,v));
                pos=sum(truth,2);
                ref=mlsf_calibration_metrics(mlsf_decide(inner,S,cal),truth,pos);
                value=mlsf_calibration_metrics(mlsf_decide(inner,a,trial),truth,pos);
                if value(2)<=ref(2)+.08 && sum(value([1 3 4]))>=sum(ref([1 3 4]))-.12
                    cal=trial;
                end
            end
            clear S
            if opts.v12 && cut>=100 && size(Y,1)>=32 && sum(inner.prior)>=2 && ...
                    nnz(X)<=.15*numel(X) && nnz(X)==nnz(X==1)
                [cal,alternative,cachedLogits] = mlsf_sparse_v12(inner,X(t,:),Y(:,t),X(v,:),Y(:,v),a,b,cal);
                if ~isempty(alternative), selected = alternative; end
                clear alternative
            end
        end
    else
        cal = choose_rule(inner,a,b,Y(:,v));
    end
    if opts.rankCalibration
        if isempty(selected), selected = a+cal.mix*(b-a); end
        ranking = mlsf_rank_fit(selected,Y(:,v),inner.prior,numel(t));
        if opts.v11
            decision=mlsf_tune_v11(inner,X(t,:),Y(:,t),X(v,:),Y(:,v),selected,ranking,cachedLogits);
        end
        clear selected direct
    end
    innerSolver = inner.solver;
    clear inner a b cachedLogits
end
rng(opts.seed,'twister');
% Once a zero bonus is chosen the final model discards the set table.
model = fit_model(X,Y,opts,n,~opts.v9 || cal.bonus>0);
if isfield(cal,'cubic') && cal.cubic
    model = mlsf_cubic_fit(model,X,Y);
end
allHinge=opts.enhance && all(cellfun(@(q) isfield(q,'hinge'),model.groups));
if allHinge && ~isfield(cal,'hingeCounts')
    if isfield(cal,'evidenceWeight'), cal = rmfield(cal,'evidenceWeight'); end
    if isfield(cal,'v9Scale'), cal = rmfield(cal,'v9Scale'); end
    if isfield(cal,'labelScale'), cal = rmfield(cal,'labelScale'); end
    % Hard margins need neither threshold tuning nor a forced positive.
    cal.threshold = .5;
    cal.exponent = 0;
    cal.mix = 1;
    cal.bonus = 0;
    cal.allowEmpty = true;
    if isfield(cal,'cubic'), cal.cubic = false; end
end
if isfield(cal,'directV6') && cal.directV6
    if isfield(cal,'hingeCounts') && allHinge
        model=mlsf_direct_v6(model,X,Y,.2);
    elseif isfield(cal,'hingeCounts')
        % The refitted supports are too wide for the hinge family.
        cal=struct('threshold',.5,'exponent',0,'mix',1,'bonus',0, ...
            'validationRows',cal.validationRows,'allowEmpty',true);
    elseif allHinge
        cal.directV6 = false;
    else
        model = mlsf_direct_v6(model,X,Y);
    end
end
if isfield(cal,'evidenceWeight')
    model.evidence=mlsf_evidence_v11(model,X,Y);
end
model.calibration = cal;
if ~isempty(ranking), model.ranking = ranking; end
if ~isempty(decision)
    model.decision=decision;
    if decision.mix>0 && nnz(X)==nnz(X==1)
        if ~isfield(model,'evidence'), model.evidence=mlsf_evidence_v11(model,X,Y); end
    else
        model.decision.mix=0;
    end
end
if isfield(model,'trainCounts'), model=rmfield(model,'trainCounts'); end
model.solver.inner = innerSolver;
if cal.bonus==0
    model = rmfield(model,{'sets','support'});
end
end

function model = fit_model(X,Y,opts,fullSize,needSets)
[n,d] = size(X);
L = size(Y,1);
K = ceil(L/opts.size);
model.options = opts;
model.dimension = d;
model.prior = mean(Y,2);
% A sparse logical scalar can lose its value on a MAT-v7 round trip.
model.nonempty = full(all(any(Y,1)));
binary = nnz(X)==nnz(X==1);
textRoot=opts.v11 && opts.textLinear && ~binary;
smooth=opts.v13 && K==1 && ~binary && ~textRoot && fullSize<=1024;
if textRoot
    % Selection is training-only. At inference each chain uses its own
    % direct mask, including for document length normalization.
    original=X;
    mass=full(sum(X,2));
    if issparse(X)
        X=spdiags(1./sqrt(max(eps,mass)),0,n,n)*spfun(@sqrt,X);
    else
        X=sqrt(X)./sqrt(max(eps,mass));
    end
end
% A binary cross-product counts co-occurrences exactly. Reuse the
% centroids' numerators for ranking, with at most 16 MiB retained.
joint = [];
if opts.v10 && binary && opts.maxFeatureFraction<1 && L*d<=2^21
    [model.membership,joint] = MLSF_META(X,Y,opts.alpha,opts.epsilon,K);
else
    model.membership = MLSF_META(X,Y,opts.alpha,opts.epsilon,K);
end
model.sets = [];
model.support = [];
if opts.setCorrection && opts.calibrate && (nargin<5 || needSets)
    [patterns,~,id] = unique(Y','rows');
    counts = accumarray(id,1);
    model.sets = sparse(patterns(counts>=2,:));
    model.support = log(counts(counts>=2));
end
if binary && nnz(X)<.15*numel(X), X = sparse(X); end
args = {X,Y,K,model.membership,opts.gamma,opts.rho,opts.maxIter,opts.enhance,opts.v5,opts.v10};
importance = [];
if opts.conditionalRank && opts.maxFeatureFraction<1 && ~textRoot && ~smooth
    [V,model.solver,importance] = MLSF_LASSO(args{:});
else
    [V,model.solver] = MLSF_LASSO(args{:});
end
model.features = cell(K,1);
model.groups = cell(K,1);
cap = max(1,floor(d*opts.maxFeatureFraction));
% Rank only nonzero Lasso entries. Boost columns useful to a rare member
% whose bit may have little influence on the combined ordinal target.
mu = full(sum(X,1))';
if opts.v13 && ~isempty(joint)
    % Reuse training-only counts for Bernoulli evidence. These arrays
    % never become part of the returned model.
    model.trainCounts=struct('joint',joint,'total',mu');
end
if binary
    energy = mu;
else
    energy = full(sum(X.^2,1))';
end
scale = sqrt(max(0,energy-mu.^2/n));
% For an all-hinge inner fit there is no hard threshold search. When
% ranking is disabled, the capped support sizes alone determine this
% branch. Keep the inner ADMM diagnostics and skip the unused chains.
if nargin<5 && opts.v12 && (~opts.v13 || fullSize-n<30 || fullSize>1024) && ...
        ~opts.rankCalibration && binary && n<=1024
    widths = min(cap,sum(V~=0 & scale>0,1));
    if all(widths>0 & widths*8<d)
        model.solver.skippedInnerHinge = true;
        return
    end
end
for j=1:K
    labels = find(model.membership==j);
    T = Y(labels,:)';
    f = find(V(:,j)~=0 & scale>0);
    if numel(f)>cap
        if ~isempty(joint)
            cross = joint(labels,f)';
        else
            cross = full(X(:,f)'*T);
        end
        assoc = cross-mu(f)*model.prior(labels)';
        assoc = abs(assoc)./max(eps,scale(f))./sqrt(max(1,sum(T,1).*(1-mean(T,1))));
        strength = abs(V(f,j)).*scale(f);
        strength = strength/max(max(strength),eps);
        if opts.coverageWeight>0
            keep = mlsf_cover_v2(strength,assoc,cap,opts.coverageWeight);
            f = sort(f(keep));
        else
            score = strength+2*max(assoc,[],2);
            if smooth
                % Restrict the search to the nonzero Lasso support. Reward
                % association with several labels, retaining a Lasso term.
                score=sqrt(sum(assoc.^2,2))+.2*strength;
            end
            if textRoot
                score=max(assoc,[],2);
            end
            if ~isempty(importance)
                rel = sqrt(sum(importance(f,labels).^2,2)).*scale(f);
                score = score+rel/max(eps,max(rel));
            end
            [~,idx] = sort(score,'descend');
            f = sort(f(idx(1:cap)));
        end
    end
    model.features{j} = f(:)';
    if strcmp(opts.classifier,'libsvm')
        q = mlsf_libsvm(full(X(:,f)),T);
    elseif opts.enhance && binary && n<=1024 && numel(f)*8<d && ~isempty(f)
        % Compact support and bounded Gram storage permit a linear hinge chain.
        q = mlsf_hinge_v3(X(:,f),T,opts.v7,opts.v12);
    elseif textRoot
        q = mlsf_fit_v3(original(:,f),T,false,opts.kernelLimit,true,true,true,true,true);
    elseif smooth
        q = mlsf_fit_v3(X(:,f),T,false,opts.kernelLimit,true,true,true,false,false,true);
    elseif opts.enhance
        q = mlsf_fit_v3(X(:,f),T,binary,opts.kernelLimit,opts.v5,opts.v7,opts.v10,opts.textLinear,false,false,opts.v13);
    else
        q = mlsf_ridge(full(X(:,f)),T,binary,opts.kernelLimit);
    end
    if isfield(q,'hinge')
        if ~isfield(model.solver,'hingeGap'), model.solver.hingeGap = 0; end
        model.solver.hingeGap = max(model.solver.hingeGap,max(q.gap));
    end
    q.labels = labels;
    model.groups{j} = q;
end
counts = cellfun(@numel,model.features);
model.sparsity = struct('count',counts,'budget',cap,'maxFraction',max(counts)/d, ...
    'meanFraction',mean(counts(model.membership))/d, ...
    'unionFraction',numel(unique([model.features{:}]))/d);
end

function cal = choose_rule(m,a,b,Y)
best = -Inf;
Y = logical(Y);
pos = sum(Y,2);
for mix=[.35 0 .75 1]
    S = a+mix*(b-a);
    for e=[0 .18 .32]
        for t=[.4 .5 .32 .26 .21 .17 .135 .10 .075 .05]
            c = struct('threshold',t,'exponent',e,'mix',mix,'validationRows',size(Y,2),'bonus',0);
            P = mlsf_decide(m,S,c);
            value = quality(P,Y,pos);
            if value>best, best=value; cal=c; end
        end
    end
end
% An optional correction may substitute a recurring training combination.
% Accept only a strict improvement on the same inner validation rows.
if ~isempty(m.support)
    base = cal;
    S = a+base.mix*(b-a);
    for bonus=[.025 .06 .12 .24]
        c = base;
        c.bonus = bonus;
        P = mlsf_decide(m,S,c);
        value = quality(P,Y,pos);
        if value>best, best=value; cal=c; end
    end
end
end

function value = quality(P,Y,pos)
tp = sum(P & Y,2);
den = pos+sum(P,2);
value = mean(all(P==Y,1)) + mean(P(:)==Y(:)) + ...
    mean(2*tp./max(1,den)) + 2*sum(tp)/max(1,sum(den));
end
