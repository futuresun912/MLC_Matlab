function m = pacc_fit(X,Y,opts)
%PACC_FIT Fit a single model using only the rows supplied here.
m.options = opts;
m.dimension = size(X,2);
[m.logitFeatures,m.parents,m.features,m.budget] = pacc_ldf(X,Y,opts);
m.node = pacc_logistic(X,Y,m.logitFeatures,m.parents,opts.lambda);
m.prior = mean(Y,1);
m.nonempty = all(any(Y,2));
if isfield(opts,'mapOnly') && opts.mapOnly
    m.features = m.logitFeatures;
    return
end
if ~strcmp(opts.mode,'reference')
    % Only recurring training combinations are eligible for a support bonus.
    [sets,~,id] = unique(Y,'rows');
    counts = accumarray(id,1);
    m.sets = sparse(sets(counts>=2,:));
    m.support = log(counts(counts>=2))';
    if strcmp(opts.mode,'sparse')
        if strcmp(opts.dependency,'adaptive') && opts.design.linear
            % Compare each recurring pattern's frequency to the independent
            % Bernoulli model. Clip the evidence for very rare combinations.
            q = min(1-eps,max(eps,m.prior));
            independent = sum(log1p(-q)) + (m.sets*log(q./(1-q)).').';
            m.lift = max(-2,min(2,m.support-log(size(Y,1))-independent));
        end
        m.local = pacc_sparse_fit(X,Y,m.features,opts.kernelLimit,opts.design);
        if strcmp(opts.dependency,'adaptive') && opts.design.prototype
            m.region = pacc_region_graph(m.local.prototype,X,Y,opts);
        end
    else
        m.kernel = pacc_kernel_fit(X,Y,opts.kernelLimit);
    end
end
end
