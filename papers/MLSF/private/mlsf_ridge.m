function q = mlsf_ridge(X,Y,binary,limit)
% Independent and conditional ridge predictors share a single factor.
[n,d] = size(X);
q.binary = binary;
q.prior = mean(Y,1);
q.order = randperm(size(Y,2));
if d==0
    q.weights = [];
    q.chain = zeros(size(Y,2));
    return
end
if binary
    q.energy = max(eps,mean(sum(X.^2,2)));
    F = X./sqrt(q.energy+sum(X.^2,2));
    lambda = .18;
else
    q.center = mean(X,1);
    q.scale = std(X,0,1);
    q.scale(q.scale==0) = 1;
    Z = max(-5,min(5,(X-q.center)./q.scale))/sqrt(d);
    q.centres = Z(randperm(n,min(n,limit)),:);
    G = mlsf_kernel(q.centres,q.centres);
    G(1:size(G,1)+1:end) = G(1:size(G,1)+1:end)+1e-6;
    q.R = chol(G);
    F = mlsf_kernel(Z,q.centres)/q.R;
    lambda = .12;
end
q.offset = mean(F,1);
F = F-q.offset;
T = Y-q.prior;
if n>=size(F,2)
    H = F'*F;
    H(1:size(H,1)+1:end) = H(1:size(H,1)+1:end)+lambda;
    R = chol(H);
    q.weights = R \ (R' \ (F'*T));
else
    H = F*F';
    H(1:n+1:end) = H(1:n+1:end)+lambda;
    R = chol(H);
    q.weights = F'*(R \ (R' \ T));
end
% Schur complement after eliminating features. Conditional coefficients
% for every chain prefix come from the same triangular factor.
C = T'*(T-F*q.weights);
C = (C+C')/2;
C(1:size(C,1)+1:end) = C(1:size(C,1)+1:end)+1;
U = chol(C(q.order,q.order));
q.chain = eye(size(C))-U \ diag(diag(U));
end
