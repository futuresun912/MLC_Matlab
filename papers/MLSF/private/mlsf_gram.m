function G = mlsf_gram(X,fast)
%MLSF_GRAM Dense column Gram with bounded temporary storage.
% A moderately sparse design can produce an almost dense Gram. In
% Octave, avoid building that matrix as a sparse intermediate. A block
% holds up to 8 MiB of dense input. V5 copies off-diagonal blocks
% by symmetry instead of computing them a second time.
if nargin<2, fast=false; end
[n,d] = size(X);
if fast && issparse(X) && d>=128 && n<=2^20 && ...
        nnz(X)>=.03*numel(X) && exist('OCTAVE_VERSION','builtin')
    G = zeros(d,d);
    width = min(128,floor(2^20/n));
    for first=1:width:d
        last = min(first+width-1,d);
        rows = first:last;
        G(rows,1:last) = full(X(:,rows))'*X(:,1:last);
        G(1:first-1,rows) = G(rows,1:first-1)';
    end
    return
end
if ~issparse(X) || d<128 || n>2^20 || nnz(X)<.04*numel(X) || ...
        ~exist('OCTAVE_VERSION','builtin')
    G = full(X'*X);
    return
end
T = X';
G = zeros(d,d);
width = min(64,floor(2^20/n));
for first=1:width:d
    idx = first:min(first+width-1,d);
    G(idx,:) = full(T(idx,:))*X;
end
end
