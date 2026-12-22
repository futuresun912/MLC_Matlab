function [H,mu] = occ_binary_cov_v9(A,v10)
%OCC_BINARY_COV_V9 Center binary counts only on observed coordinates.
% A = [features labels]. A column with mean zero is identically zero
% in this training subset. Preserve its original index and exact zero
% covariance without allocating a dense d-by-d array of empty columns.
if nargin<2, v10=false; end
[n,p] = size(A);
mu = full(mean(A,1));
if issparse(A) && p>=256 && 3*nnz(mu)<=p
    keep = find(mu);
    H = sparse(p,p);
    if isempty(keep), return; end
    u = mu(keep);
    H(keep,keep) = centered(A(:,keep),u,v10);
else
    H = centered(A,mu,v10);
end
end

function H = centered(A,u,v10)
[n,d] = size(A);
if ~v10 || ~issparse(A) || d<128 || n>2^20 || nnz(A)<.022*numel(A)
    H = occ_chain_gram(A)-n*(u'*u);
    return
end
% Binary products count shared nonzeros exactly. Evaluate the upper
% block triangle only and subtract each symmetric mean product once.
% Bound the dense left operand by 8 MiB, even for tall inputs.
width = min(64,floor(2^20/n));
H = zeros(d,d);
for first=1:width:d
    idx = first:min(first+width-1,d);
    tail = first:d;
    B = full(A(:,idx)')*A(:,tail)-n*(u(idx)'*u(tail));
    H(idx,tail) = B;
    H(tail,idx) = B';
end
end
