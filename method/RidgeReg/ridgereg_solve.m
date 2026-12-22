function [W,S] = ridgereg_solve(X,Y,lambda)
%RIDGEREG_SOLVE Multi-output ridge regression without adding an intercept.
%   W minimizes ||X*W - Y||_F^2 + lambda*||W||_F^2. Fit the smaller
%   of the feature and sample systems. At lambda=0 use minimum norm.
%   S = Y'*(Y - X*W) + lambda*I is the Schur complement for adding
%   regularized response columns to X. Request it for classifier chains.
validateattributes(lambda,{'numeric'},{'real','scalar','finite','nonnegative'});
lambda = double(lambda);
X = real_matrix(X);
Y = real_matrix(Y);
[n,d] = size(X);
if n == 0 || size(Y,1) ~= n
    error('MLC:TrainingSize','X and Y must have the same positive row count.');
end
L = size(Y,2);
if d == 0 || L == 0
    W = zeros(d,L);
    if nargout > 1, S = full(Y'*Y) + lambda*eye(L); end
    return
end
if lambda == 0
    W = pinv(full(X))*Y;
    if nargout > 1
        E = Y - X*W;
        S = full(E'*E);
    end
    return
end
if d <= n
    A = full(X'*X);
else
    A = full(X*X');
end
A(1:size(A,1)+1:end) = A(1:size(A,1)+1:end) + lambda;
[R,flag] = chol(A);
if flag ~= 0
    % An extremely ill-scaled design can lose the diagonal shift.
    % Use the original design rather than adding an unrequested penalty.
    [U,D,V] = svd(full(X),'econ');
    k = min(d,n);
    sigma = diag(D(1:k,1:k));
    W = V(:,1:k)*bsxfun(@times,sigma./(sigma.^2+lambda),U(:,1:k)'*Y);
    if nargout > 1
        E = Y - X*W;
        S = E'*E + lambda*(W'*W);
    end
elseif d <= n
    Z = R' \ full(X'*Y);
    W = R \ Z;
    if nargout > 1
        S = full(Y'*Y) - Z'*Z;
    end
else
    Z = R' \ full(Y);
    W = X'*(R \ Z);
    % I - X*(X'*X + lambda*I)^(-1)*X' = lambda*(X*X' + lambda*I)^(-1)
    if nargout > 1, S = lambda*(Z'*Z); end
end
if nargout > 1
    S = (S + S')*0.5;
    S(1:L+1:end) = S(1:L+1:end) + lambda;
end
end

function X = real_matrix(X)
validateattributes(X,{'numeric','logical'},{'2d','real'});
if issparse(X), values = nonzeros(X); else, values = X(:); end
if any(~isfinite(values))
    error('MLC:Finite','Ridge regression requires finite inputs.');
end
X = double(X);
end
