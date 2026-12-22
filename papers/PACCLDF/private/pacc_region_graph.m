function g = pacc_region_graph(proto,X,Y,opts)
%PACC_REGION_GRAPH Fit a second polytree on label-local region evidence.
% Each node sees only its own unnormalized local evidence and its parents.
% A residual coupled to another label suggests a useful edge even after
% local feature evidence has explained most of the marginal association.
[~,s] = pacc_prototype_scores(proto,X,true);
U = asinh(s);
L = size(Y,2);
local = num2cell(1:L);
base = pacc_logistic(U,Y,local,cell(1,L),opts.lambda);
residual = Y-1./(1+exp(-pacc_logits(base,U)));
B = (normalize_columns(residual)'*normalize_columns(Y)).^2;
W = (B+B')/2;
g.parents = pacc_tree(W,opts.maxParents);
% Do not force weak links. This heuristic uses the sample size to set a
% penalty on one extra parameter. The resulting forest remains acyclic.
for j=1:L
    p = g.parents{j};
    g.parents{j} = p(size(Y,1)*W(j,p)>log(size(Y,1)));
end
g.node = pacc_logistic(U,Y,local,g.parents,opts.lambda);
end

function A = normalize_columns(A)
A = A-mean(A,1);
A = A./max(eps,sqrt(sum(A.^2,1)));
end
