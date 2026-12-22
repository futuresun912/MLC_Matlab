function k = pacc_kernel_fit(X,Y,limit)
%PACC_KERNEL_FIT Shared nonlinear evidence complements the local logits.
% For larger tasks, solve a linear system in feature space instead of
% storing a full Gram matrix. The neighbour channel remains nonlinear.
[n,d] = size(X);
k.sparseInput = all(X(:)==0 | X(:)==1) || (min(X(:))>=0 && nnz(X)<0.12*numel(X));
if k.sparseInput
    k.center = zeros(1,d);
    k.scale = ones(1,d);
else
    k.center = mean(X,1);
    k.scale = std(X,0,1);
    k.scale(k.scale==0) = 1;
end
Z = pacc_transform(k,X);
k.Z = Z;
k.Y = sparse(Y);
k.primal = (n>limit && d<=limit);
if k.primal
    A = [Z, ones(n,1)];
    H = A'*A;
    diagonal = 1:(d+2):(numel(H)-1);
    H(diagonal) = H(diagonal)+1;
    k.alpha = H \ (A'*Y);
else
    % For very wide and tall inputs use a deterministic subset of centres.
    k.centres = 1:n;
    if n>limit
        ids = pacc_order(n,101);
        k.centres = ids(1:limit);
    end
    A = Z(k.centres,:);
    G = pacc_kernel(k,A,A);
    G(1:size(G,1)+1:end) = G(1:size(G,1)+1:end)+0.18;
    k.alpha = G \ Y(k.centres,:);
end
end
