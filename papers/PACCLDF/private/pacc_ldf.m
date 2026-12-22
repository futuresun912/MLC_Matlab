function [features, parents, support, budget] = pacc_ldf(X, Y, opts)
%PACC_LDF Label-dependent feature selection and graph construction.
% The two MI normalizations differ: the graph uses Eq. (25) on large
% problems, while CFS always uses symmetrical uncertainty (Eq. 21).
[n, L] = size(Y);
large = opts.largeScale;
if isempty(large), large = L >= 100; end
r = opts.featureFraction;
if isempty(r)
    if large, r = 0.05; else, r = 0.15; end
end

[candidates, Z, xy, yy, budget, gain] = mlig(X, Y, r, opts);
isSparse = isfield(opts,'mode') && strcmp(opts.mode,'sparse');
if isSparse
    % Limit every local branch, not only the conditional logistic node.
    limit = max(1,floor(size(X,2)*opts.maxFeatureFraction));
    for j=1:L
        candidates{j} = candidates{j}(1:min(end,limit));
    end
end
W = yy.mi ./ max(eps, min(yy.h, yy.h.'));
if ~large && n >= 6 && L > 1
    W = conditional_mi(X, Y, opts, r);
end
W(1:L+1:end) = 0;
parents = pacc_tree(W, opts.maxParents);
if isSparse && strcmp(opts.selector,'screen')
    features = candidates;
    support = candidates;
    return
end

% Reuse feature-feature counts across labels, restricted to the union of
% MLIG candidates. Chunk joint entropies to limit temporary allocations.
used = unique([candidates{:}]);
idx = zeros(1, size(X,2));
idx(used) = 1:numel(used);
A = Z.hi(:,used);
B = Z.lo(:,used);
h = Z.h(used);
xx = zeros(numel(used));
for first = 1:256:numel(used)
    block = first:min(first+255,numel(used));
    mi = pair_mi(A(:,block), B(:,block), h(block), A, B, h, Z.lut);
    xx(block,:) = 2*mi ./ max(eps, h(block).' + h);
end
xx(1:size(xx,1)+1:end) = 0;
syy = 2*yy.mi ./ max(eps, yy.h.' + yy.h);
features = cell(1,L);
for j = 1:L
    c = candidates{j};
    p = parents{j};
    sub = idx(c);
    % Fixed parent contributions to the relevance sum and to the
    % squared merit denominator in Eqs. (20)-(21).
    rel = sum(syy(p,j));
    den = numel(p) + sum(sum(syy(p,p)));
    increment = 1 + 2*sum(xy(c,p),2);
    scores = xy(c,j);
    if isSparse && ~strcmp(opts.selector,'forward')
        % Relevance is on the symmetrical uncertainty scale. The gain
        % term is specific to the target, never to the redundancy terms.
        scores = scores + 2*gain(c,j)./max(eps,Z.h(c).'+yy.h(j));
        keep = backward(xx(sub,sub),scores,increment,rel,den);
        features{j} = reshape(c(keep),1,[]);
        continue
    end
    best = rel / sqrt(max(den,1));
    taken = false(numel(c),1);
    for step = 1:numel(c)
        merit = (rel + scores) ./ sqrt(den + increment);
        merit(taken) = -Inf;
        [value,k] = max(merit);
        if value <= best + 1e-12, break; end
        best = value;
        taken(k) = true;
        rel = rel + scores(k);
        den = den + increment(k);
        increment = increment + 2*xx(sub,sub(k));
    end
    features{j} = reshape(c(taken),1,[]);
end
support = features;
if isSparse, support = candidates; end
end

function keep = backward(Q,relevance,increment,total,den)
% Start with all screened columns. A removal subtracts the target
% relevance, all fixed-parent costs and twice the remaining redundancy.
% Do not let strong parents erase the entire local signal. The search
% may remove up to one fifth of the already capped candidate set.
m = numel(relevance);
keep = true(m,1);
total = total + sum(relevance);
den = den + sum(increment) + sum(Q(:));
cost = increment + 2*sum(Q,2);
for step = 1:floor(m/5)
    merit = (total-relevance)./sqrt(max(1,den-cost));
    merit(~keep) = -Inf;
    [value,k] = max(merit);
    if value <= total/sqrt(den)+1e-12, break; end
    den = den-cost(k);
    total = total-relevance(k);
    keep(k) = false;
    cost = cost-2*Q(:,k);
end
end

function [candidates,Z,xy,yy,budget,gain] = mlig(X,Y,r,opts)
% Binary columns keep their nominal categories. Numeric columns use
% three bins split at the training mean +/- one standard deviation.
[n,L] = size(Y);
d = size(X,2);
numeric = full(any(X ~= 0 & X ~= 1,1));
Xn = full(X(:,numeric));
mu = mean(Xn,1);
sd = std(Xn,0,1);
A = X ~= 0;
A(:,numeric) = Xn > mu + sd;
B = sparse(n,d);
B(:,numeric) = sparse(double(Xn < mu - sd));
A = sparse(double(A));
Y = sparse(double(Y));
E = sparse(n,L);
q = (0:n)'/n;
lut = -q.*log(max(realmin,q));
hx = entropy3(A,B,lut);
hy = entropy3(Y,E,lut);
mi = pair_mi(A,B,hx,Y,E,hy,lut);
% IR in Eq. (9) has the same numerator for all labels. Its scale
% cancels in Eq. (19). Exclude absent labels from the estimate.
count = full(sum(Y,1));
valid = count > 0;
beta = zeros(1,L);
if any(valid)
    ir = max(count)./count(valid);
    beta(valid) = mean(ir)./(ir*(1 + std(ir)/mean(ir)));
end
budget = min(d,max(1, floor(d*r*(1 + 2*tanh(beta/2)))));
if strcmp(opts.mode,'sparse') && any(numeric) && nnz(X)>.5*numel(X)
    % Replace exact copies by one representative during ranking.
    [~,first] = unique(X.','rows');
    duplicate = true(1,d); duplicate(first)=false;
    mi(duplicate,:) = 0;
end
% Keep the internal graph screen unchanged across selection policies.
% The caller requesting a full feature screen also receives the extra gain.
gain = zeros(size(mi));
if nargout>=6 && strcmp(opts.mode,'sparse') && strcmp(opts.selector,'regularized')
    gain = pacc_joint_gain(X,full(Y),mi);
end
rankScore = mi+gain;
if nargout>=6 && strcmp(opts.mode,'sparse') && strcmp(opts.selector,'regularized') ...
        && strcmp(opts.dependency,'adaptive')
    design = pacc_local_design(X,full(Y),Inf,n);
    if design.prototype
        % Re-rank MI-eligible columns by displacement and by separation
        % across labels. Ambiguous training rows count less in each mean.
        wt = full(Y)./max(1,full(sum(Y,2))).^2;
        centres = (wt./max(eps,sum(wt,1)))'*X;
        spread = max(eps,std(X,0,1));
        separation = std(centres(valid,:),0,1)./spread;
        if nnz(valid)>1 && any(separation>0)
            contrast = (abs(centres-mean(X,1))./spread+.1).*separation;
            rankScore = contrast';
            rankScore(mi<=0) = -Inf;
        end
    end
end
[~,order] = sort(rankScore,1,'descend');
candidates = cell(1,L);
for j = 1:L
    k = min(budget(j),nnz(mi(:,j)>0));
    candidates{j} = order(1:k,j).';
end
if nargout > 1
    Z = struct('hi',A,'lo',B,'lut',lut,'h',hx);
    xy = 2*mi ./ max(eps,hx.' + hy);
    yy.h = hy;
    yy.mi = pair_mi(Y,E,hy,Y,E,hy,lut);
    yy.mi(1:L+1:end) = 0;
end
end

function h = entropy3(A,B,lut)
a = full(sum(A,1));
b = full(sum(B,1));
h = reshape(lut(1+a) + lut(1+b) + lut(1+size(A,1)-a-b),1,[]);
end

function mi = pair_mi(A,B,h,C,D,g,lut)
% Each variable has two explicit indicator columns and an implicit
% remaining category. Evaluate H(X)+H(Y)-H(X,Y) from integer counts.
n = size(A,1);
a = full(sum(A,1)).';
b = full(sum(B,1)).';
c = full(sum(C,1));
d = full(sum(D,1));
% Use BLAS once sparse multiplication would traverse many paths.
if nnz(A)*nnz(C) > 0.001*numel(A)*numel(C)
    ac = full(A).'*full(C);
else
    ac = full(A.'*C);
end
if nnz(B)==0 && nnz(D)==0
    joint = term(ac,lut) + term(a-ac,lut) + term(c-ac,lut) ...
          + term(n-a-c+ac,lut);
else
    ad = full(A.'*D);
    bc = full(B.'*C);
    bd = full(B.'*D);
    joint = term(ac,lut) + term(ad,lut) + term(bc,lut) + term(bd,lut) ...
          + term(a-ac-ad,lut) + term(b-bc-bd,lut) ...
          + term(c-ac-bc,lut) + term(d-ad-bd,lut) ...
          + term(n-a-b-c-d+ac+ad+bc+bd,lut);
end
mi = h.' + g - joint;
mi(mi<1e-12) = 0;
end

function z = term(count,lut)
z = reshape(lut(1+count),size(count));
end

function W = conditional_mi(X,Y,opts,r)
% Eq. (13) on an internal holdout. Fit the unconditional logistic model
% once per label. For each possible parent, reuse the feature coefficients
% as an offset and fit two intercept corrections (parent absent/present).
% This avoids training O(L^2) full multivariate classifiers.
[n,L] = size(Y);
perm = pacc_order(n,opts.seed);
holdout = perm(1:floor(n/3));
fit = perm(floor(n/3)+1:end);
Yfit = full(Y(fit,:));
Xfit = X(fit,:);
c = mlig(Xfit,Yfit,r,opts);
if isfield(opts,'mode') && strcmp(opts.mode,'sparse')
    limit = min(64,max(1,floor(size(X,2)*opts.maxFeatureFraction)));
    for j=1:L, c{j} = c{j}(1:min(end,limit)); end
end
node = pacc_logistic(Xfit,Yfit,c,cell(1,L),opts.lambda);
base = pacc_logits(node,Xfit);
test = pacc_logits(node,X(holdout,:));
prob = sigmoid(test);
if isfield(opts,'mode') && strcmp(opts.mode,'sparse')
    % One simultaneous ridge-Newton update for all conditional intercepts.
    % Each product has one column per parent state, instead of refitting
    % L*(L-1) regressions or allocating an N-by-L-by-L tensor.
    pred = sigmoid(base);
    residual = Yfit-pred;
    curvature = pred.*(1-pred);
    w1 = (residual'*Yfit) ./ (curvature'*Yfit + 2*opts.lambda);
    w0 = (residual'*(1-Yfit)) ./ (curvature'*(1-Yfit) + 2*opts.lambda);
    W = zeros(L);
    for j=1:L
        p0 = sigmoid(test(:,j)+max(-4,min(4,w0(j,:))));
        p1 = sigmoid(test(:,j)+max(-4,min(4,w1(j,:))));
        q = prob(:,j);
        W(j,:) = mean((1-prob).*bernoulli_kl(p0,q) + prob.*bernoulli_kl(p1,q),1);
    end
    W = max(0,(W+W.')/2);
    return
end
W = zeros(L);
for j = 1:L
    if all(Yfit(:,j)==Yfit(1,j)), continue; end
    shifts = zeros(2,L);
    for k = 1:2
        include = Yfit == (k-1);
        delta = zeros(1,L);
        for iter = 1:12
            p = sigmoid(base(:,j) + delta);
            grad = sum(include.*(p-Yfit(:,j)),1) + 2*opts.lambda*delta;
            hess = sum(include.*p.*(1-p),1) + 2*opts.lambda;
            step = max(-1,min(1,grad./max(eps,hess)));
            delta = delta - step;
            if max(abs(step)) < 1e-5, break; end
        end
        shifts(k,:) = delta;
    end
    p0 = sigmoid(test(:,j)+shifts(1,:));
    p1 = sigmoid(test(:,j)+shifts(2,:));
    q = prob(:,j);
    W(j,:) = mean((1-prob).*bernoulli_kl(p0,q) + prob.*bernoulli_kl(p1,q),1);
end
W = max(0,(W+W.')/2);
end

function p = sigmoid(x)
p = max(1e-8,min(1-1e-8,1./(1+exp(-x))));
end

function kl = bernoulli_kl(p,q)
kl = p.*log(p./q) + (1-p).*log((1-p)./(1-q));
end
