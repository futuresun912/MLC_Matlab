function order = occ_order(X,Y,dim,kmax,H)
%OCC_ORDER Greedy COS order on nonconstant labels, with cached increments.
if nargin<5, H=[]; end
q = size(Y,2);
if q<2, order = 1:q; return; end
Z = occ_disc(components(X,dim,H));
A = zeros(q);
for col=1:size(Z,2)
    for state=-1:1
        rows = Z(:,col)==state;
        if any(rows)
            T = Y(rows,:);
            A = A + (nnz(rows)/size(Y,1))*occ_mi(T,T);
        end
    end
end
A = A/size(Z,2);
A(1:q+1:end) = 0;
order = zeros(1,q);
[~,order(1)] = max(sum(A,1));
score = zeros(q,1);
for i=1:q-1
    j = order(i);
    score = score+A(:,j);
    score(j) = -inf;
    if kmax>0 && i>1
        % The historical sliding window retains the full-prefix divisor.
        pool = find(isfinite(score));
        prev = order(max(1,i-kmax):i-1);
        delta = occ_cmi(Y(:,pool),Y(:,j),Y(:,prev));
        score(pool) = score(pool) + sum(delta,2)/(i-1);
    end
    [~,order(i+1)] = max(score);
end
end

function Z = components(X,dim,H)
% Principal scores without explicitly centering a large sparse matrix.
[n,d] = size(X);
r = min([dim,n,d]);
if d<=n
    mu = full(mean(X,1));
    if ~isempty(H)
        G = full(H(1:d,1:d));
    else
        G = full(X'*X) - n*(mu'*mu);
    end
else
    G = full(X*X');
    mu = mean(G,1);
    G = G-mu-mu'+mean(mu);
end
if d>n || isempty(H), G = (G+G')/2; end
if ~any(G(:)), Z = zeros(n,1); return; end
if size(G,1)>128 && 4*r<size(G,1)
    opts = struct('v0',sin((1:size(G,1))'),'tol',1e-9,'disp',0);
    [U,E,flag] = eigs(G,r,'lm',opts);
else
    flag = 1;
end
if flag~=0, [U,E] = eig(G); end
[values,idx] = sort(diag(E),'descend');
U = U(:,idx(1:r));
if d<=n
    Z = X*U - mu*U;
else
    Z = U .* sqrt(max(0,values(1:r)'));
end
% Choose a fixed sign in case a rounded bin boundary meets an observation.
[~,ix] = max(abs(Z),[],1);
Z = Z .* sign(Z(ix+(0:r-1)*n));
end
