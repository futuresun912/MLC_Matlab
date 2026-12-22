function [A,B] = occ_shared_predict(a,X)
% Score bounded blocks. Keep only high cosine similarities and shrink
% posterior mass in the absence of sufficiently close training vectors.
n = size(X,1);
X = sparse(double(X));
X = spdiags(1./sqrt(max(1,full(sum(X.^2,2)))),0,n,n)*X;
S = (X*a.W+a.bias)';
A = S(1:a.L,:);
B = A;
if ~isfield(a,'reference'), return; end
% On Octave, a dense query tile can avoid the nearly full intermediate
% sparse similarity matrix. Bound the extra query storage by 8 MiB.
tile = exist('OCTAVE_VERSION','builtin') && size(X,2)<=8192 && ...
    nnz(a.reference)>=.032*numel(a.reference);
for first=1:128:n
    c = first:min(first+127,n);
    Q = X(c,:);
    if tile, Q = full(Q); end
    G = full(Q*a.reference);
    [i,j,s] = find(G.*(G>=.4));
    K = sparse(i,j,s.^8,numel(c),size(G,2));
    weight = full(sum(K,2))';
    % One unit of prior mass at 0.8^8.
    B(:,c) = (.16*A(:,c)+full(K*a.labels)')./(.16+weight);
end
if ~isempty(a.sets)
    [v,k] = max(S(a.L+1:end,:),[],1);
    t = v>=.16;
    B(:,t) = full(a.sets(k(t),:))';
end
end
