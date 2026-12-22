function [ridge,local] = pacc_sparse_scores(a,X,features)
% No row normalization uses columns outside the current label's mask.
if a.linear
    % Dense-by-sparse products avoid materializing a nearly full sparse
    % result when a sizable fraction of input columns are nonzero.
    if ~issparse(X) && nnz(X)>.05*numel(X)
        V = X;
    else
        V = sparse(X);
    end
    energy = full((V.^2)*a.mask);
    ridge = full(V*a.beta)./sqrt(a.scale+energy)+a.bias;
    local = full(V*a.raw)+a.base;
else
    ridge = repmat(a.prior,size(X,1),1);
    local = ridge;
    for j=1:numel(features)
        q = a.node{j};
        if isempty(q), continue; end
        Z = pacc_transform(q,X(:,features{j}));
        for start=1:512:size(X,1)
            rows = start:min(start+511,size(X,1));
            [K,S] = pacc_kernel(q,Z(rows,:),q.centres);
            if ~isfield(a,'stumps'), ridge(rows,j) = K*q.beta; end
            if ~isfield(a,'prototype')
                w = exp(17*(S-max(S,[],2)));
                local(rows,j) = (w*q.labels)./sum(w,2);
            end
        end
    end
end
if isfield(a,'stumps'), ridge = tree_predict(a.stumps,X); end
ridge = max(0,min(1,ridge));
local = max(0,min(1,local));
end
