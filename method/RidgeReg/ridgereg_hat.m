function H = ridgereg_hat(X,lambda,Y)
%RIDGEREG_HAT Ridge projection without an intercept.
%   H = ridgereg_hat(X,lambda) returns the full N-by-N hat matrix.
%   H = ridgereg_hat(X,lambda,Y) computes its action on Y directly.
if nargin < 3
    H = double(X)*ridgereg_pinv(X,lambda);
else
    H = double(X)*ridgereg_solve(X,Y,lambda);
end
end
