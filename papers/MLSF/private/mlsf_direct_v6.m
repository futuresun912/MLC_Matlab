function m = mlsf_direct_v6(m,X,Y,lambda)
% Raw count evidence complements the length-normalized ridge score on
% sparse, low-cardinality binary tasks. Use exactly the existing mask.
% No intercept. A zero row carries no direct positive evidence.
hinge=nargin>=4;
if ~hinge, lambda = 2; end
for j=1:numel(m.groups)
    q = m.groups{j};
    f = m.features{j};
    if isempty(f) || (~hinge && isfield(q,'hinge')), continue; end
    A = double(X(:,f));
    T = double(Y(q.labels,:)');
    [n,d] = size(A);
    if d<=n
        H = mlsf_gram(A,true);
        B = A'*T;
    else
        H = mlsf_gram(A',true);
        B = T;
    end
    h = size(H,1);
    H(1:h+1:end) = H(1:h+1:end)+lambda;
    R = chol((H+H')/2);
    W = R\(R'\B);
    if d>n, W = A'*W; end
    q.directV6 = W;
    m.groups{j} = q;
end
end
