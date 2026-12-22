function a = occ_shared_fit(X,Y,useCache)
% Auxiliary normalized ridge on the complete binary descriptor. Include
% common label sets as extra targets rather than relying on bit codes.
if nargin<3, useCache=false; end
[n,d] = size(X);
X = sparse(double(X));
X = spdiags(1./sqrt(max(1,full(sum(X.^2,2)))),0,n,n)*X;
a.reference = X';
a.labels = sparse(double(Y));
a.L = size(Y,2);
a.sets = [];
T = a.labels;
if nnz(sum(T,2)>1)>n/2
    j = (1:a.L)';
    pack = sparse(j,ceil(j/32),2.^mod(j-1,32));
    [~,first,key] = unique(full(T*pack),'rows');
    [f,ix] = sort(accumarray(key,1),'descend');
    ix = ix(1:min(128,nnz(f>=3)));
    a.sets = T(first(ix),:);
    hot = sparse(1:n,key,1,n,numel(first));
    T = [T hot(:,ix)];
end
mu = full(mean(X,1));
p = full(mean(T,1));
if d<=n
    if useCache, G = occ_chain_gram(X); else, G = full(X'*X); end
    G = G-n*(mu'*mu);
    R = chol((G+G')/2+eye(d));
    a.W = R\(R'\(full(X'*T)-n*(mu'*p)));
else
    Z = full(X)-mu;
    R = chol(Z*Z'+eye(n));
    a.W = Z'*(R\(R'\(full(T)-p)));
end
a.bias = p-mu*a.W;
end
