function a = occ_margin(X,Y,opts)
% Low-cardinality binary data can have many redundant indicator columns.
% Fit a shared bank of regularized margin models using observed columns.
n = size(X,1);
a.columns = find(any(X,1));
F = sparse(double(X(:,a.columns)));
a.L = size(Y,2);
a.W = zeros(size(F,2),a.L);
a.b = zeros(a.L,1);
a.iterations = zeros(1,a.L);
a.converged = true(1,a.L);
for j=1:a.L
    positives = nnz(Y(:,j));
    if positives==0 || positives==n
        a.b(j) = double(positives==n);
        continue
    end
    [w,b,info] = occ_svm(F,Y(:,j),opts.C,opts.maxIter,opts.tol);
    a.W(:,j) = w*.5;
    a.b(j) = .5*(1+b);
    a.iterations(j) = info.iterations;
    a.converged(j) = info.converged;
end
end
