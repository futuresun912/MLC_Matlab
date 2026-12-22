function [w,b,info] = occ_svm(X,y,C,maxIter,tol,first)
%OCC_SVM L2-regularized linear SVM with squared hinge loss.
%   Both w and b are penalized. The objective is
%   .5*(w'*w+b^2) + C*sum(max(0,1-t.*(X*w+b)).^2), t = 2*y-1.
%   A damped Newton step uses only examples inside the margin.
% An optional unregularized binary Gram matrix includes the bias. Use it
% only when all rows are active, and keep the same objective/gap tests.
if nargin<6, first=[]; end
denseLeft = ~isempty(first) && issparse(X) && exist('OCTAVE_VERSION','builtin');
t = 2*full(double(y(:)))-1;
n = size(X,1);
if ~issparse(X) && nnz(X) < .12*numel(X), X = sparse(X); end
A = [X ones(n,1)];
% A binary sparse matrix needs only column sums for the CG diagonal.
binaryColumns = min(size(A))>280 && issparse(A) && nnz(A)==nnz(A==1);
AT = [];
v = zeros(size(A,2),1);
v(end) = sum(t)/(n+.5/C);
z = repmat(v(end),n,1);
r = t.*max(0,1-t.*z);
f = .5*(v'*v)+C*(r'*r);
for iter = 0:maxIter
    g = v-(2*C)*(A'*r);
    % Taking dual multipliers 2*C*abs(r) yields gap = .5*norm(g)^2.
    gap = .5*(g'*g);
    if ~isfinite(gap) || ~isfinite(f)
        error('oCC:Scale','Nonfinite SVM objective or gradient. Rescale the training data.');
    end
    converged = gap <= tol^2*max(1,f);
    if converged || iter == maxIter, break; end
    active = r ~= 0;
    if all(active)
        B = A;
    elseif issparse(A) && nnz(active)<.3*n
        % Sparse matrices store columns contiguously. Cache a transpose
        % once the active set is small and gather just those examples.
        if isempty(AT), AT = A'; end
        B = AT(:,active)';
    else
        B = A(active,:);
    end
    if size(B,1)==n
        cache = first;
    else
        cache = [];
    end
    step = newton_step(B,t(active),v,g,C,binaryColumns,cache,denseLeft);
    slope = g'*step;
    if ~(slope < 0)
        step = -g;
        slope = -2*gap;
    end
    change = A*step;
    scale = 1;
    while true
        candidate = v + scale*step;
        residual = t.*max(0,1-t.*(z+scale*change));
        value = .5*(candidate'*candidate)+C*(residual'*residual);
        if value <= f + 1e-4*scale*slope + 8*eps(f), break; end
        scale = scale/2;
        if scale < eps, break; end
    end
    if scale < eps, break; end
    v = candidate;
    z = A*v;
    r = t.*max(0,1-t.*z);
    f = .5*(v'*v)+C*(r'*r);
end
w = v(1:end-1);
b = v(end);
info = struct('iterations',iter,'converged',converged,'objective',f, ...
    'gap',gap,'gradientNorm',sqrt(2*gap));
end

function step = newton_step(B,t,v,g,C,binaryColumns,cache,denseLeft)
% The quadratic for the current active set is a ridge problem. Solve in
% the smaller space when it is small, otherwise use matrix-free Newton-CG.
[m,d] = size(B);
if m == 0
    step = -v;
    return
end
k = min(m,d);
if k <= 280
    if ~isempty(cache)
        H = cache;
    elseif denseLeft && numel(B)<=2^20
        % Binary counts sum exactly. Multiplying a bounded dense left
        % operand by the sparse right avoids a nearly full sparse result.
        if d <= m, H = full(B')*B; else, H = full(B)*B'; end
    elseif d <= m
        H = full(B'*B);
    else
        H = full(B*B');
    end
    H(1:k+1:end) = H(1:k+1:end) + .5/C;
    % Large, nearly duplicate columns can round away the diagonal update
    % in the Gram matrix. Fall through to the matrix-free solve in that case.
    [L,flag] = chol(H,'lower');
    if flag == 0
        if d <= m
            step = L'\(L\(B'*t))-v;
        else
            step = B'*(L'\(L\t))-v;
        end
        return
    end
end
% Precondition with the diagonal of I+2*C*B'*B. An inexact solve early
% in training avoids expensive work on an active set that may change.
if binaryColumns
    sqNorm = full(sum(B,1))';
else
    sqNorm = full(sum(B.*B,1))';
end
invDiag = 1./(1+2*C*sqNorm);
step = zeros(d,1);
r = -g;
p = invDiag.*r;
rho = r'*p;
target = 1e-3*rho;
for j = 1:60
    Hp = p + (2*C)*(B'*(B*p));
    alpha = rho/(p'*Hp);
    step = step + alpha*p;
    r = r - alpha*Hp;
    z = invDiag.*r;
    next = r'*z;
    if next <= target, break; end
    p = z + (next/rho)*p;
    rho = next;
end
end
