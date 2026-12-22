function [Z,Vm] = FaIE_encode(Y,M,X,lambda,alpha)
%FAIE_ENCODE Top eigenvectors of Y*Y' + alpha*X/(X'*X+lambda*I)*X'.
%   Solve in the smaller of sample and joint label-feature spaces.
if nargin < 5, alpha = 0.1; end
validateattributes(alpha,{'numeric'},{'real','scalar','finite','nonnegative'});
validateattributes(lambda,{'numeric'},{'real','scalar','finite','nonnegative'});
lambda = double(lambda);
alpha = double(alpha);
X = double(X);
Y = double(Y);
[n,d] = size(X);
L = size(Y,2);
if size(Y,1) ~= n, error('MLC:Shape','Row counts must match.'); end

if d+L < n
    % When X'*X + lambda*I = R'*R, Omega = F*F' with
    % F = [Y, sqrt(alpha)*X/R]. Never form the N-by-N Omega here.
    G = full(X'*X);
    [R,flag] = chol(G+lambda*eye(d));
    if flag == 0 && lambda > 0
        C = sqrt(alpha)*(full(Y'*X)/R);
        B = alpha*(R' \ (G/R));
        [U,s] = mlc_label_basis([full(Y'*Y),C; C',B],M);
        Z = Y*U(1:L,:) + X*(R \ (sqrt(alpha)*U(L+1:end,:)));
    else
        % Zero penalty or a small diagonal lost to rounding.
        [P,S,~] = svd(full(X),'econ');
        t = diag(S);
        if lambda == 0
            w = double(t > max(n,d)*eps(max(t)));
        else
            w = t./sqrt(t.^2+lambda);
        end
        F = [full(Y), bsxfun(@times,P,sqrt(alpha)*w')];
        [U,s] = mlc_label_basis(F'*F,M);
        Z = F*U;
    end
    Z = bsxfun(@rdivide,Z,sqrt(s)');
else
    Omega = full(Y*Y') + alpha*ridgereg_hat(X,lambda);
    Z = mlc_label_basis(Omega,M);
end
if isempty(Z), Z = zeros(n,1); end
Vm = Y'*Z;
end
