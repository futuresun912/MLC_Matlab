function P = ridgereg_pinv(X,lambda)
%RIDGEREG_PINV Regularized pseudoinverse. For products with Y prefer
%   ridgereg_solve(X,Y,lambda) to avoid constructing this D-by-N array.
validateattributes(lambda,{'numeric'},{'real','scalar','finite','nonnegative'});
validateattributes(X,{'numeric','logical'},{'2d','real','finite'});
lambda = double(lambda);
X = double(X);
[n,d] = size(X);
if d == 0 || n == 0
    P = zeros(d,n);
elseif lambda == 0
    P = pinv(full(X));
elseif d <= n
    P = (full(X'*X) + lambda*eye(d)) \ full(X');
else
    P = full(X') / (full(X*X') + lambda*eye(n));
end
end
