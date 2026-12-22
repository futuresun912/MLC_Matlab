function [V,info,importance] = MLSF_LASSO(X,Y,K,m,gamma,rho,maxIter,accelerate,fastGram,v10)
%MLSF_LASSO Select features for each meta-label with a shared ADMM solve.
%   V = MLSF_LASSO(X,Y,K,m,gamma,rho) minimizes
%       0.5 * norm(X*V-Z,'fro')^2 + gamma * sum(abs(V(:))).
%   X is N-by-D, Y is L-by-N and m assigns each label to a group in 1:K.
%   Each column of V (D-by-K) specifies one group's direct support.
%   [V,info] = MLSF_LASSO(...,maxIter) reports residuals and convergence.
%   maxIter defaults to 100. rho is the positive ADMM penalty.
%   The optional third output contains absolute ridge coefficients for
%   individual centered labels scaled by their norms when n >= active
%   width. It is [] for wider designs and unused by the original solver.
%   Optional accelerate=true removes all-zero columns from the linear system
%   and caches a well-conditioned shift operator for repeated ADMM solves.
%   Optional fastGram=true computes dense Gram tiles in Octave when useful.
%   Optional v10=true uses adaptive Gram products on sparse binary
%   inputs. The ADMM objective and stopping rule are unchanged.
if nargin < 10, v10 = false; end
validateattributes(v10,{'logical','numeric'},{'real','scalar','binary'});
if nargin < 9, fastGram = false; end
validateattributes(fastGram,{'logical','numeric'},{'real','scalar','binary'});
if nargin < 8, accelerate = false; end
validateattributes(accelerate,{'logical','numeric'},{'real','scalar','binary'});
if nargin < 7 || isempty(maxIter), maxIter = 100; end
validateattributes(X,{'numeric','logical'},{'2d','real','nonempty'});
if issparse(X)
    % Implicit entries are zero. Avoid materializing a dense finite mask.
    validateattributes(nonzeros(X),{'numeric','logical'},{'finite'});
else
    validateattributes(X,{'numeric','logical'},{'finite'});
end
[n,d] = size(X);
validateattributes(Y,{'numeric','logical'},{'real','2d','binary','nonempty','ncols',n});
L = size(Y,1);
validateattributes(K,{'numeric'},{'real','scalar','integer','positive','<=',L});
validateattributes(m,{'numeric'},{'real','vector','integer','numel',L,'>=',1,'<=',K});
validateattributes(gamma,{'numeric'},{'real','scalar','nonnegative','finite'});
validateattributes(rho,{'numeric'},{'real','scalar','positive','finite'});
validateattributes(maxIter,{'numeric'},{'real','scalar','integer','positive','finite'});
X = double(X);
K = double(K);
gamma = double(gamma);
rho = double(rho);
maxIter = double(maxIter);

% The first label is the least significant bit in the original encoding.
% Sorting reversed bit strings preserves the order even above 53 labels.
Z = zeros(n,K);
for j = 1:K
    ids = find(m==j);
    if isempty(ids)
        error('MLSF:EmptyGroup','Each meta-label must contain at least one label.');
    elseif numel(ids)==1
        Z(:,j) = Y(ids,:).';
    else
        bits = full(Y(ids(end:-1:1),:).');
        [~,~,index] = unique(bits,'rows');
        Z(:,j) = (index-1)/max(1,max(index)-1);
    end
end

% Removing all-zero columns leaves their ADMM iterates identically zero.
% Keep the original dimension in the stopping rule.
width = d;
if accelerate
    active = find(any(X,1));
    if ~isempty(active) && numel(active)<d
        X = X(:,active);
        d = numel(active);
    end
end

% Factor the smaller shifted Gram matrix just once for all groups.
if n >= d
    fastSparse = v10 && issparse(X) && nnz(X)==nnz(X==1);
    if fastSparse
        H = mlsf_gram_v7(X);
        XtZ = (Z.'*X).';
    else
        H = mlsf_gram(X,fastGram);
        XtZ = X.'*Z;
    end
else
    if fastGram, H = mlsf_gram(X.',true); else, H = full(X*X.'); end
end
h = min(n,d);
H(1:h+1:end) = H(1:h+1:end) + rho;
R = chol(H);
cache = accelerate && h>=32 && h<=1200 && maxIter>30;
if ~cache, clear H; end
P = [];
Rt = R.';
V = zeros(d,K);
U = zeros(d,K);
threshold = gamma/rho;
absTol = sqrt(width*K)*1e-4;
relTol = 1e-2;
for iter = 1:maxIter
    % Only amortize the operator setup when the initial iterations
    % did not converge quickly. Reject any ill-conditioned inverse.
    if iter==17 && cache
        P = inv(H);
        condition = 1/(norm(H,1)*norm(P,1));
        if ~isfinite(condition) || condition<sqrt(eps), P=[]; end
        clear H
    end
    B = V-U;
    if n >= d
        rhs = XtZ+rho*B;
    else
        rhs = Z-X*B;
    end
    if isempty(P)
        W = R \ (Rt \ rhs);
    else
        W = P*rhs;
    end
    if n<d, W = B+X.'*W; end
    oldV = V;
    shifted = W+U;
    V = max(0,shifted-threshold)-max(0,-shifted-threshold);
    residual = W-V;
    U = U+residual;
    primal = norm(residual,'fro');
    dual = rho*norm(V-oldV,'fro');
    primalTol = absTol + relTol*max(norm(W,'fro'),norm(V,'fro'));
    dualTol = absTol + relTol*rho*norm(U,'fro');
    converged = primal <= primalTol && dual <= dualTol;
    if converged, break; end
end
if nargout > 1
    info = struct('iterations',iter,'usedCache',~isempty(P),'activeDimension',d,'converged',converged, ...
        'primal',primal,'dual',dual,'primalTolerance',primalTol, ...
        'dualTolerance',dualTol, ...
        'objective',0.5*norm(X*V-Z,'fro')^2+gamma*sum(abs(V(:))));
end
if nargout>2
    % Individual-label fit shares the shifted Gram factor of the Lasso solver.
    % Scores here affect order only inside the nonzero support of a group.
    importance = [];
    if n>=d
        Y = double(Y);
        mu = full(mean(Y,2));
        if fastSparse
            target = ((Y-mu)*X).';
        else
            target = X.'*(Y-mu).';
        end
        B = R \ (Rt \ target);
        importance = abs(B)./sqrt(max(1,n*mu.*(1-mu)))';
        if d<width
            tmp = importance;
            importance = zeros(width,L);
            importance(active,:) = tmp;
        end
    end
end
if d<width
    values = V;
    V = zeros(width,K);
    V(active,:) = values;
end
end
