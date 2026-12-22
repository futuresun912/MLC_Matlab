function [V,s] = mlc_label_basis(G,M)
%MLC_LABEL_BASIS Leading positive eigenspace of a small symmetric Gram matrix.
validateattributes(M,{'numeric'},{'scalar','positive','integer','finite'});
G = full(G);
[U,S] = eig((G+G')/2);
[s,idx] = sort(diag(S),'descend');
r = min(double(M),nnz(s > size(G,1)*eps(max(abs(s)))));
s = reshape(s(1:r),[],1);
V = U(:,idx(1:r));
end
