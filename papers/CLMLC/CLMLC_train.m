function model = CLMLC_train(X,Y,opts)
%CLMLC_TRAIN Fit a supervised projection, clusters and local label chains.
%   model = CLMLC_train(X,Y,opts) expects N-by-D data and L-by-N labels.
%   Options (defaults in parentheses) are the projection dimension d (30),
%   cluster count k (100), target group size n (5), seed (1), and
%   grouping ('kmeans' on label rows, or 'spectral' on local affinities).
%   With refine=true (default false) and at least 25 rows, select an
%   extended local prediction rule using only a training holdout.
%   Alternatively, enhance=true uses a shared ridge head and a bounded
%   two-stage local chain. This extension does not require a second fit.
%   Set enhance=true and v4=true to enable rare-label support checks,
%   training-only binary column compression and sparse cross-products.
%   Add v5=true to accelerate sparse Gram and score computations.
%   Add v6=true for tiled assignment, lazy empty-cluster losses and
%   bounded local cross-products. Requires enhance, v4 and v5.
%   Add v7=true for smaller distance tiles, reduced label workspace and
%   repeated squaring for the binary local kernel. Requires v6=true.
%   Add v8=true for tiled binary marker tests and a rare-label
%   co-occurrence guard on marker-rich inputs. Requires v7=true.
%   Add v9=true for one-marker substitutions and a duplicate-positive
%   context check on the same inputs. Requires v8=true.
%   Add v10=true for column-oriented Lloyd iterations. Requires v9=true.
%   v11=true keeps V10 centroid updates, uses the original orientation
%   for assignment, reuses empty-cluster distances and batches label counts.
%   Requires v10=true.
%   Add v12=true for bounded sparse products and reuse of sparse
%   targets and batch prediction constants. Requires v11=true.
%   Add v13=true to reuse distances to stationary centres and factor
%   moderately wide sparse local target systems. Requires v12=true.
if nargin < 3, opts = struct(); end
defaults = struct('d',30,'k',100,'n',5,'seed',1,'grouping','kmeans','refine',false,'exactGuard',false, ...
    'enhance',false,'v4',false,'v5',false,'v6',false,'v7',false,'v8',false,'v9',false,'v10',false,'v11',false,'v12',false,'v13',false);
keys = fieldnames(defaults);
if ~isstruct(opts) || ~isscalar(opts) || ~all(ismember(fieldnames(opts),keys))
    error('CLMLC:Options','Expected a scalar struct with documented fields.');
end
for i=1:numel(keys)
    key = keys{i};
    if ~isfield(opts,key), opts.(key) = defaults.(key); end
end
for key={'d','n','k'}
    validateattributes(opts.(key{1}),{'numeric'},{'scalar','real','finite','integer','positive'});
    opts.(key{1}) = double(opts.(key{1}));
end
validateattributes(opts.seed,{'numeric'},{'scalar','real','integer','>=',0,'<',2^32});
validateattributes(opts.refine,{'logical','numeric'},{'scalar','real','binary'});
opts.refine = logical(opts.refine);
validateattributes(opts.exactGuard,{'numeric','logical'},{'real','scalar','binary'});
opts.exactGuard = logical(opts.exactGuard);
validateattributes(opts.enhance,{'numeric','logical'},{'real','scalar','binary'});
opts.enhance = logical(opts.enhance);
validateattributes(opts.v4,{'numeric','logical'},{'real','scalar','binary'});
opts.v4 = logical(opts.v4);
validateattributes(opts.v5,{'numeric','logical'},{'real','scalar','binary'});
opts.v5 = logical(opts.v5);
validateattributes(opts.v6,{'numeric','logical'},{'real','scalar','binary'});
opts.v6 = logical(opts.v6);
validateattributes(opts.v7,{'numeric','logical'},{'real','scalar','binary'});
opts.v7 = logical(opts.v7);
validateattributes(opts.v8,{'numeric','logical'},{'real','scalar','binary'});
opts.v8 = logical(opts.v8);
validateattributes(opts.v9,{'numeric','logical'},{'real','scalar','binary'});
opts.v9 = logical(opts.v9);
validateattributes(opts.v10,{'numeric','logical'},{'real','scalar','binary'});
opts.v10 = logical(opts.v10);
validateattributes(opts.v11,{'numeric','logical'},{'real','scalar','binary'});
opts.v11 = logical(opts.v11);
validateattributes(opts.v12,{'numeric','logical'},{'real','scalar','binary'});
opts.v12 = logical(opts.v12);
validateattributes(opts.v13,{'numeric','logical'},{'real','scalar','binary'});
opts.v13 = logical(opts.v13);
if opts.v13 && ~opts.v12
    error('CLMLC:V13','v13 requires v12=true and all preceding enhancement flags.');
end
if opts.v12 && ~opts.v11
    error('CLMLC:V12','v12 requires v11=true and all preceding enhancement flags.');
end
if opts.v11 && ~opts.v10
    error('CLMLC:V11','v11 requires v10=true and all preceding enhancement flags.');
end
if opts.v10 && ~opts.v9
    error('CLMLC:V10','v10 requires v9=true and all preceding enhancement flags.');
end
if opts.v9 && ~opts.v8
    error('CLMLC:V9','v9 requires v8=true and all preceding enhancement flags.');
end
if opts.v8 && ~opts.v7
    error('CLMLC:V8','v8 requires v7=true, v6=true, v5=true, v4=true and enhance=true.');
end
if opts.v7 && ~opts.v6
    error('CLMLC:V7','v7 requires v6=true, v5=true, v4=true and enhance=true.');
end
if opts.v6 && ~opts.v5
    error('CLMLC:V6','v6 requires v5=true, v4=true and enhance=true.');
end
if opts.v5 && ~opts.v4
    error('CLMLC:V5','v5 requires v4=true and enhance=true.');
end
if opts.v4 && ~opts.enhance
    error('CLMLC:V4','v4 requires enhance=true.');
end
if opts.enhance && (opts.refine || opts.exactGuard || ~strcmpi(opts.grouping,'kmeans'))
    error('CLMLC:Enhance','enhance uses its own grouping and decision rule.');
end
if opts.exactGuard && ~opts.refine
    error('CLMLC:Guard','exactGuard requires refine=true.');
end
opts.grouping = validatestring(opts.grouping,{'kmeans','spectral'});
validateattributes(X,{'logical','numeric'},{'2d','real','nonempty'});
cl_finite(X);
if opts.v7
    % Binary validation on the nonzeros avoids full-size logical temporaries
    % for the dense, low-prevalence label matrices used by the benchmarks.
    validateattributes(Y,{'logical','numeric'},{'2d','real','nonempty','ncols',size(X,1)});
    if nnz(Y)<.15*numel(Y)
        Y = sparse(double(Y));
        if ~all(nonzeros(Y)==1), error('CLMLC:Labels','Expected binary labels.'); end
    else
        validateattributes(Y,{'logical','numeric'},{'binary'});
    end
else
    validateattributes(Y,{'logical','numeric'},{'2d','real','binary','nonempty','ncols',size(X,1)});
end
state = rng;
cleanup = onCleanup(@() rng(state));
rng(double(opts.seed),'twister');
X = double(X);
Y = double(Y);
if opts.enhance
    model = cl_fused(X,Y,opts);
    return
end
cal = [];
if opts.refine && size(X,1)>=25
    order = randperm(size(X,1));
    n = round(numel(order)/5);
    train = order(n+1:end);
    valid = order(1:n);
    inner = fit_model(X(train,:),Y(:,train),opts,[true true]);
    cal = cl_calibrate(inner,X(valid,:),full(Y(:,valid)));
    if opts.exactGuard
        cal = cl_guard_v2(inner,X(valid,:),full(Y(:,valid)),cal);
    end
    clear inner
    rng(double(opts.seed),'twister');
end
auxiliary = [false false];
if ~isempty(cal), auxiliary = cal.weights(2:3)>0; end
model = fit_model(X,Y,opts,auxiliary);
model.calibration = cal;
end

function model = fit_model(X,Y,opts,auxiliary)
model.options = opts;
% A sparse logical scalar can lose its value on a MAT-v7 round trip.
model.nonempty = full(all(any(Y,1)));
model.labels = size(Y,1);
[Z,~,r,model.centres,model.projection,model.center] = ...
    CLMLC_cluster(X,Y',[],opts.d,opts.k);
model.local = cell(size(model.centres,1),1);
for c=1:numel(model.local)
    id = r==c;
    active = find(any(Y(:,id),2));
    [~,q] = CLMLC_local(Z(id,:),full(Y(active,id)),[],opts.n,opts.grouping);
    q.active = active;
    if any(auxiliary) && ~isempty(active)
        labels = full(Y(active,id))';
        if auxiliary(1), q.projected = ridge_fit(Z(id,:),labels,0.01); end
        if auxiliary(2), q.original = ridge_fit(cl_normalize(X(id,:)),labels,0.1); end
    end
    model.local{c} = q;
end
end

function a = ridge_fit(X,T,lambda)
% Save the smaller primal or dual representation for each local fit.
X = [ones(size(X,1),1),X];
if size(X,1)<size(X,2)
    G = full(X*X');
    G(1:size(G,1)+1:end) = G(1:size(G,1)+1:end)+lambda;
    a.weights = G\T;
    a.basis = X;
else
    G = full(X'*X);
    G(1:size(G,1)+1:end) = G(1:size(G,1)+1:end)+lambda;
    a.weights = G\(X'*T);
end
end
