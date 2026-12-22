function [Z,Zt,r,C,U,mu,W] = CLMLC_cluster(X,Y,Xt,d,k,L,fast,compact,lean,columnwise,reuse,adaptive,stationary)
%CLMLC_CLUSTER Supervised OPLS projection and k-means on training rows.
%   This helper accepts N-by-L Y. The public CLMLC interface takes L-by-N.
%   Optional L marks the leading label columns when appending extra
%   regression targets to Y. Only the first L are used by the projection.
%   Set optional fast=true for the V5 blocked sparse Gram calculation.
%   The optional compact flag enables V6 Lloyd workspace reduction.
%   Set lean=true on V7 to scale centres once per assignment.
%   Set columnwise=true with lean for V10 column-oriented Lloyd updates.
%   V11 reuse=true uses a single pass for assignment and refill losses.
%   V12 adaptive=true tiles wide sparse designs in the dual solve and
%   caches small projected row blocks across Lloyd iterations.
%   V13 stationary=true reuses winning distances for stationary centres.
if nargin<13, stationary = false; end
if nargin<12, adaptive = false; end
if nargin<11, reuse = false; end
if nargin<10, columnwise = false; end
if nargin<9, lean = false; end
if nargin<8, compact = false; end
if nargin<7, fast = false; end
X = double(X);
mu = full(mean(X,1));
[N,D] = size(X);
sparseMoments = issparse(Y) && issparse(X) && D<=N;
if sparseMoments
    Y = double(Y);
else
    Y = full(double(Y));
    Y = Y-mean(Y,1);
end
if nargin<6, L = size(Y,2); end
compressed = nargin>5 && D<=N && D<L;
% Solve the regularized least squares problem in the smaller space.
% Center sparse inputs via the Gram matrix to avoid a dense N-by-D copy.
if ~issparse(X)
    X = X-mu;
end
if D<=N
    if fast
        G = cl_gram(X,reuse);
    else
        G = full(X'*X);
    end
    % With sparse Y, centering after multiplication avoids densifying
    % the N-by-L targets. The same column-sum correction works in both cases.
    B = full(X'*Y);
    if issparse(X)
        G = G-N*(mu'*mu);
        B = B-mu'*full(sum(Y,1));
    end
    G(1:D+1:end) = G(1:D+1:end)+1;
    if compressed
        % For many labels diagonalize the smaller feature-space matrix.
        R = chol(G);
        T = R'\B;
        W = R\T;
        H = T(:,1:L)*T(:,1:L)';
    else
        W = G\B;
        H = B(:,1:L)'*W(:,1:L);
    end
else
    if fast && issparse(X)
        G = cl_gram(X',reuse,adaptive);
    else
        G = full(X*X');
    end
    if issparse(X)
        t = mean(G,2);
        G = G-t-t'+mean(t);
    end
    G(1:N+1:end) = G(1:N+1:end)+1;
    A = G\Y;
    W = X'*A;
    if issparse(X), W = W-mu'*sum(A,1); end
    H = Y(:,1:L)'*(Y(:,1:L)-A(:,1:L));
end
% These temporaries can otherwise survive all Lloyd iterations.
if lean, clear A B G Y T; end
[V,S] = eig((H+H')/2);
[s,idx] = sort(diag(S),'descend');
% Suppress directions without supervised signal before whitening.
tol = max([N D L])*eps(max(1,s(1)));
rankUsed = min(d,nnz(s>tol));
if rankUsed==0
    U = zeros(D,1);
elseif compressed
    U = R\V(:,idx(1:rankUsed));
else
    U = (W(:,1:L)*V(:,idx(1:rankUsed)))./sqrt(s(1:rankUsed))';
end
offset = mu*U;
Z = X*U;
if issparse(X), Z = Z-offset; end
Zt = [];
if ~isempty(Xt), Zt = double(Xt)*U-offset; end
if lean, clear H V S R; end
[r,C] = cl_kmeans(Z,min(k,N),compact,lean,columnwise,reuse,adaptive,stationary);
end
