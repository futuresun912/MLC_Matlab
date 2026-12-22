function a = pacc_sparse_fit(X,Y,features,limit,design)
% Label-wise regression using only the measured direct support of that node.
[n,d] = size(X);
L = size(Y,2);
a.prior = mean(Y,1);
a.linear = design.linear;
if a.linear
    % Two shrinkage levels, with different degrees of local length scaling.
    a.mask = sparse(d,L);
    a.beta = sparse(d,L);
    a.raw = sparse(d,L);
    a.bias = a.prior;
    a.base = a.prior;
    a.scale = ones(1,L);
    for j=1:L
        f = features{j};
        if isempty(f) || a.prior(j)==0 || a.prior(j)==1, continue; end
        Z = X(:,f);
        a.mask(f,j) = 1;
        energy = full(sum(Z.^2,2));
        e = max(1e-8,mean(energy));
        a.scale(j) = e;
        W = Z ./ sqrt(e+energy);
        [a.beta(f,j),a.bias(j)] = linear_fit(W,Y(:,j),0.45);
        [a.raw(f,j),a.base(j)] = linear_fit(Z,Y(:,j),0.20*e);
    end
else
    if design.prototype
        % A common width across dimensions is meaningful only when input
        % units are similar. Allow the training holdout to reject this vote.
        a.prototype = pacc_prototype_fit(X,Y,features);
    end
    if design.stumps
        % Rank-based splits are robust to scale differences on small
        % problems with many empty targets. Bound the exact Gram size.
        a.stumps = tree_fit(X,Y,features);
    end
    % Nyström basis shared by row index only. Distances and transforms
    % are fit separately for each label in its own selected subspace.
    centres = pacc_order(n,71);
    centres = centres(1:min([limit,n,384]));
    a.node = cell(1,L);
    for j=1:L
        f = features{j};
        if isempty(f) || a.prior(j)==0 || a.prior(j)==1, continue; end
        if design.stumps && design.prototype, continue; end
        V = X(:,f);
        q.center = mean(V,1);
        q.scale = max(1e-12,std(V,0,1));
        q.sparseInput = false;
        Z = pacc_transform(q,V);
        q.centres = Z(centres,:);
        q.labels = Y(centres,j);
        if design.stumps
            a.node{j} = q;
            continue
        end
        K = pacc_kernel(q,Z,q.centres);
        H = K'*K+0.14*K(centres,:);
        H(1:size(H,1)+1:end) = H(1:size(H,1)+1:end)+1e-7;
        q.beta = H \ (K'*Y(:,j));
        a.node{j} = q;
    end
end
end

function [b,c] = linear_fit(Z,y,ridge)
mu = full(mean(Z,1));
G = full(Z'*Z) - (size(Z,1)*mu')*mu;
G(1:size(G,1)+1:end) = G(1:size(G,1)+1:end) + ridge;
b = G \ (Z'*(y-mean(y)));
c = mean(y)-mu*b;
end
