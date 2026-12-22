function q = mlsf_hinge_v3(X,Y,v7,collapse)
% Linear hinge chain, C=1, unregularized intercept. Share the Gram
% matrix across the chain and update it by a rank-one term per node.
if nargin<3, v7=false; end
if nargin<4, collapse=false; end
[n,L] = size(Y);
% Identical feature/target rows remain identical at every chain node.
% Their dual variables may be combined by adding their C=1 capacities.
% Preserve first-occurrence order for deterministic coordinate ties.
capacity = 1;
if collapse && n>=32 && numel(X)+numel(Y)<=2^20
    [~,ids,bin] = unique([full(X) Y],'rows','first');
    if numel(ids)<n
        [ids,order] = sort(ids);
        capacities = accumarray(bin,1);
        capacity = capacities(order);
        X = X(ids,:);
        Y = Y(ids,:);
        n = numel(ids);
    end
end
q.order = randperm(L);
q.hinge = cell(1,L);
q.bias = zeros(1,L);
q.gap = zeros(1,L);
G = full(X*X');
for j=q.order
    y = Y(:,j);
    t = 2*y-1;
    a = zeros(n,1);
    if all(y==y(1))
        q.bias(j) = t(1);
    else
        upper = capacity.*y;
        lower = upper-capacity;
        diagG = diag(G);
        g = t;
        for it=1:3000
            up = g;
            up(a>=upper-1e-10) = -Inf;
            down = g;
            down(a<=lower+1e-10) = Inf;
            [hi,u] = max(up);
            [lo,v] = min(down);
            if hi-lo<=1e-3 || it==3000, break; end
            % Choose the second coordinate by predicted dual improvement.
            curves = max(1e-12,diagG(u)+diagG-2*G(:,u));
            merit = max(0,hi-down).^2./curves;
            [~,v] = max(merit);
            curve = curves(v);
            lo = down(v);
            step = min([upper(u)-a(u),a(v)-lower(v),(hi-lo)/max(eps,curve)]);
            a(u) = a(u)+step;
            a(v) = a(v)-step;
            g = g-step*(G(:,u)-G(:,v));
        end
        q.bias(j) = (hi+lo)/2;
        q.gap(j) = max(0,hi-lo);
    end
    q.hinge{j} = X'*a;
    if v7 && j==q.order(end), break; end
    if v7 && nnz(y)<n/2
        % A binary outer product is one only at positive-positive pairs.
        pos = find(y);
        G(pos,pos) = G(pos,pos)+1;
    else
        G = G+y*y';
    end
    X = [X y]; %#ok<AGROW>
end
end
