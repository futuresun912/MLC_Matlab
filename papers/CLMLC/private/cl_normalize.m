function Z = cl_normalize(X)
%CL_NORMALIZE Unit-length input rows for local ridge prediction.
d = max(eps,sqrt(full(sum(X.^2,2))));
if issparse(X)
    n = size(X,1);
    Z = spdiags(1./d,0,n,n)*X;
else
    Z = X./d;
end
end
