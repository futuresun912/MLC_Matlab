function [A,B,W,mu] = mlc_pca(X,T,percent)
%MLC_PCA Deterministic training-only PCA on the smaller Gram matrix.
%   percent is a fraction of the original feature count, not variance.
%   Keep at most the numerical rank. A constant design maps to one zero.
validateattributes(X,{'numeric','logical'},{'real','2d','finite','nonempty'});
validateattributes(T,{'numeric','logical'},{'real','2d','finite','ncols',size(X,2)});
validateattributes(percent,{'numeric'},{'real','scalar','>',0,'<=',1});
X = double(X);
T = double(T);
[n,d] = size(X);
mu = full(mean(X,1));
constant = full(max(X,[],1) == min(X,[],1));
mu(constant) = full(X(1,constant));
if all(constant)
    W = zeros(d,1);
    A = zeros(n,1);
    B = zeros(size(T,1),1);
    return
end
k = max(1,round(double(percent)*d));
% Avoid materializing the dense centered design for sparse inputs.
if issparse(X)
    % A constant column has an exact zero centered contribution.
    if any(constant), X(:,constant) = 0; end
    offset = mu;
    offset(constant) = 0;
    if d <= n
        G = full(X'*X) - n*(offset'*offset);
    else
        G = full(X*X');
        G = bsxfun(@minus,G,mean(G,1));
        G = bsxfun(@minus,G,mean(G,2));
    end
else
    X = bsxfun(@minus,X,mu);
    if d <= n, G = X'*X; else, G = X*X'; end
end
[V,S] = eig((G+G')/2);
[s,idx] = sort(diag(S),'descend');
r = min([n-1,k,nnz(s > max(n,d)*eps(max(abs(s))))]);
if r == 0
    W = zeros(d,1);
else
    W = V(:,idx(1:r));
    if d > n
        coeff = W;
        W = X'*coeff;
        if issparse(X), W = W - offset'*sum(coeff,1); end
        W = bsxfun(@rdivide,W,sqrt(s(1:r))');
    end
    % Fix the sign convention without perturbing the caller's RNG.
    [~,j] = max(abs(W),[],1);
    W = bsxfun(@times,W,sign(W(j+(0:r-1)*d)));
end
A = X*W;
if issparse(X), A = bsxfun(@minus,A,offset*W); end
if issparse(T)
    B = bsxfun(@minus,T*W,mu*W);
else
    B = bsxfun(@minus,T,mu)*W;
end
end
