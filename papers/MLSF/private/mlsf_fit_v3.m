function q = mlsf_fit_v3(X,Y,binary,limit,fastGram,v7,v10,textLinear,textRoot,smooth,v13)
% Ridge with an unpenalized intercept. Keep sparse designs uncentered.
if nargin<11, v13=false; end
if nargin<10, smooth = false; end
if nargin<9, textRoot=false; end
if nargin<8, textLinear=false; end
if nargin<7, v10 = false; end
if nargin<6, v7 = false; end
if nargin<5, fastGram = false; end
[n,d] = size(X);
if d==0
    q = mlsf_ridge(full(X),Y,binary,limit);
    return
end
q.binary = binary;
q.prior = mean(Y,1);
q.order = randperm(size(Y,2));
% Keep the original weighted input for the meta-label graph and Lasso.
% Compress document-length outliers only after selecting this group.
if textLinear && ~binary
    q.textLinear=true;
    if textRoot
        q.textRoot=true;
        if issparse(X), X=spfun(@sqrt,X); else, X=sqrt(X); end
    else
        if issparse(X), X=spfun(@log1p,X); else, X=log1p(X); end
    end
    energy=full(sum(X.^2,2));
    binary=true; % use the linear solve below, q.binary remains false
elseif binary
    energy=full(sum(X,2));
end
if binary
    q.energy = mean(energy);
    if textRoot, q.energy=.1*q.energy; end
    den = sqrt(energy+q.energy);
    if issparse(X)
        F = spdiags(1./den,0,n,n)*X;
    else
        F = X./den;
    end
    lambda = .18;
else
    X = full(X);
    q.center = mean(X,1);
    q.scale = std(X,0,1);
    q.scale(q.scale==0) = 1;
    Z = max(-5,min(5,(X-q.center)./q.scale))/sqrt(d);
    if smooth, q.smooth = true; Z = Z/sqrt(2); end
    q.centres = Z(randperm(n,min(n,limit)),:);
    G = mlsf_kernel(q.centres,q.centres,v7);
    G(1:size(G,1)+1:end) = G(1:size(G,1)+1:end)+1e-6;
    F = mlsf_kernel(Z,q.centres,v7);
    lambda = .12;
    if smooth, lambda = 1; end
end
offset = full(mean(F,1));
T = Y-q.prior;
h = size(F,2);
if binary && n<h
    W = full(F)-offset;
    H = W*W';
    H(1:n+1:end) = H(1:n+1:end)+lambda;
    R = chol(H);
    q.weights = W'*(R\(R'\T));
else
    % The landmark penalty lambda * G absorbs the whitening factor.
    if v7
        H = mlsf_gram_v7(F);
    else
        H = mlsf_gram(F,fastGram);
    end
    H = H-n*(offset'*offset);
    if binary
        H(1:h+1:end) = H(1:h+1:end)+lambda;
    else
        H = H+lambda*G;
    end
    if v13 && binary
        % The shifted masked Gram is symmetric. chol reads its upper
        % triangle, avoiding an extra transpose and two dense buffers.
        R = chol(H);
    else
        R = chol((H+H')/2);
    end
    if v10 && issparse(F)
        rhs = (T'*F)';
    else
        rhs = F'*T;
    end
    q.weights = R\(R'\rhs);
end
q.intercept = q.prior-offset*q.weights;
if v7 && ~(binary && n<h) && h<n
    % Reuse F'*T from the ridge solve. This avoids another full
    % training pass for the chain's residual cross-covariance.
    C = T'*T-rhs'*q.weights;
else
    C = T'*(T-full(F*q.weights));
end
C = (C+C')/2;
C(1:size(C,1)+1:end) = C(1:size(C,1)+1:end)+1;
U = chol(C(q.order,q.order));
q.chain = eye(size(C))-U\diag(diag(U));
end
