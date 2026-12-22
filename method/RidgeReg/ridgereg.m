function [W,S] = ridgereg(Y,X,lambda)
%RIDGEREG Multi-output ridge with a regularized intercept in the first row.
%   Legacy argument order. [ones(N,1), X]*W approximates Y.
%   Optional S is the regularized response Schur complement.
X = [ones(size(X,1),1), double(X)];
if nargout > 1
    [W,S] = ridgereg_solve(X,Y,lambda);
else
    W = ridgereg_solve(X,Y,lambda);
end
end
