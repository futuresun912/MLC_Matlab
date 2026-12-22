function [W, W1, W2] = TwoStage_DR(X, Y, opts)
% function [W, W1, W2] = TwoStage_DR(X, Y, opts)
% This function provides the uniform interface for the two-stage approach
% for all dimensionality reduction algorithms.
%
% ============= Input Description ============
% X: d-by-n data matrix.
% Y: k-by-n label matrix. Y(i,j) is either 1 or 0.
% opts: please refer to dr_opts function.
% ============= Output Description ============
% Two-stage approach
% 1. W, W1 and W2: W1 is the solution of the first stage, and W2 is the solution of the
% second stage. W = W1*W2 is the final solution.
%
%
%
% Copyright(c) Liang Sun (sun.liang@asu.edu), Shuiwang Ji (shuiwang.ji@asu.edu), and Jieping Ye (jieping.ye@asu.edu), Arizona State Univerisity
%

opts = dr_opts(opts);
X = double(X);
[d,n] = size(X);
if n ~= size(Y,2)
    error('MLC:Shape','X and Y must contain the same number of observations.');
end
if strcmpi(opts.type,'hsl')
    H = Y_decompose(Y,opts.Lap_type);
else
    H = Y_decompose(Y,opts.type);
end

% Legacy OPLS and HSL callers supply centered columns. DRwrapper passes
% raw features to preserve sparsity until the smaller Gram matrix is built.
mu = zeros(d,1);
if isfield(opts,'centerX') && opts.centerX
    mu = full(mean(X,2));
    if ~issparse(X)
        X = bsxfun(@minus,X,mu);
        mu(:) = 0;
    end
end
lambda = double(opts.reg_2norm);
cross = X*H - mu*sum(H,1);
if strcmpi(opts.alg,'2s-lsqr')
    % Stack sqrt(lambda)*I to obtain the same penalty as the direct solve.
    Xc = X;
    if any(mu), Xc = bsxfun(@minus,full(X),mu); end
    design = [Xc'; sqrt(lambda)*speye(d)];
    W1 = zeros(d,size(H,2));
    for i = 1:size(H,2)
        [W1(:,i),flag] = lsqr(design,[H(:,i); zeros(d,1)], ...
                              opts.lsqr_tol,opts.lsqr_maxiter);
        if flag ~= 0, warning('MLC:LSQR','LSQR did not converge for column %d.',i); end
    end
else
    % Exact ridge. No random rank-200 approximation or explicit inverse.
    fallback = lambda == 0;
    if ~fallback
        if d <= n
            G = full(X*X') - n*(mu*mu');
        else
            G = full(X'*X);
            if any(mu)
                G = bsxfun(@minus,G,mean(G,1));
                G = bsxfun(@minus,G,mean(G,2));
            end
        end
        G(1:size(G,1)+1:end) = G(1:size(G,1)+1:end) + lambda;
        [R,flag] = chol((G+G')/2);
        fallback = flag ~= 0;
        if ~fallback
            if d <= n
                W1 = R \ (R' \ cross);
            else
                A = R \ (R' \ H);
                W1 = X*A - mu*sum(A,1);
            end
        end
    end
    if fallback
        [U,S,V] = svd(bsxfun(@minus,full(X),mu),'econ');
        k = min(d,n);
        s = diag(S(1:k,1:k));
        r = nnz(s > max(d,n)*eps(max(s)));
        s = reshape(s(1:r),[],1);
        W1 = U(:,1:r)*bsxfun(@times,s./(s.^2+lambda),V(:,1:r)'*H);
    end
end

% Solve in label space. Never divide by null directions. The default cap
% remains 50, and a degenerate problem produces one zero coordinate.
D = W1'*cross;
[V,S] = eig((D+D')/2);
[s,idx] = sort(diag(S),'descend');
k = opts.k;
if k < 1, k = 50; end
r = min([k,d,n-1,nnz(s > max(size(D))*eps(max(1,max(abs(s)))))]);
if r == 0
    W2 = zeros(size(D,1),1);
    W = zeros(d,1);
else
    W2 = bsxfun(@rdivide,V(:,idx(1:r)),sqrt(s(1:r))');
    W = W1*W2;
    [~,j] = max(abs(W),[],1);
    signs = sign(W(j+(0:r-1)*d));
    W = bsxfun(@times,W,signs);
    W2 = bsxfun(@times,W2,signs);
end
end
