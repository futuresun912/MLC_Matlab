function F = mlsf_unit_rows(X)
% Normalizing zero vectors leaves them unchanged.
X = double(X);
norms = sqrt(full(sum(X.^2,2)));
norms(norms==0) = 1;
if issparse(X)
    n = size(X,1);
    F = spdiags(1./norms,0,n,n)*X;
else
    F = X./norms;
end
end
