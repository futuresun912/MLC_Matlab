function m = cl_fused(X,Y,opts)
%CL_FUSED Share one supervised solve between labels and recurring sets.
% Unobserved binary columns should not dilute cosine similarities.
if opts.v4 && all(nonzeros(X)==1)
    % Compress low-density labels before marker discovery. Reuse the
    % sparse labels for both the marker test and the main solve.
    if opts.v5 && nnz(Y)<.15*numel(Y), Y = sparse(Y); end
    [m.binaryInfo,X] = cl_markers(X,Y,opts.v8,opts.v9);
    [X,m.map] = cl_map(X);
    m.map.width = m.binaryInfo.width;
    if nnz(Y)<.15*numel(Y), Y = sparse(Y); end
else
    [X,m.map] = cl_map(X);
end
m.labels = size(Y,1);
m.options = opts;
% A sparse logical scalar can lose its value on a MAT-v7 round trip.
m.nonempty = full(all(any(Y,1)));
N = size(X,1);
density = nnz(Y)/numel(Y);
% The density-dependent cutoffs are fixed heuristics, not fitted on a
% validation or test fold. Do not use set prediction for mostly singletons.
m.calibration.threshold = min(.425,max(.225,.34*min(sqrt(density/.02),(density/.02)^.25)));
m.calibration.setThreshold = min(.20,max(.10,.16*sqrt(density/.02)));
m.sets = zeros(m.labels,0);
sets = zeros(N,0);
if nnz(sum(Y,1)>1)>N/2
    % Pack groups of 32 binary indicators exactly in double precision.
    j = (1:m.labels)';
    pack = sparse(j,ceil(j/32),2.^mod(j-1,32));
    [~,first,key] = unique(full((pack'*Y)'),'rows');
    count = accumarray(key,1);
    [f,ix] = sort(count,'descend');
    ix = ix(1:min(192,nnz(f>=3)));
    m.sets = full(Y(:,first(ix)));
    indicators = sparse(1:N,key,1,N,numel(first));
    if opts.v4 && issparse(Y)
        sets = indicators(:,ix);
    else
        sets = full(indicators(:,ix));
    end
end
if opts.v4 && issparse(Y), sets = sparse(sets); end
% A V12 options struct uses the original cluster interface.
v13 = isfield(opts,'v13') && opts.v13;
extra = {};
if v13, extra = {true}; end
[Z,~,r,m.centres,m.projection,m.center,m.shared] = ...
    CLMLC_cluster(X,[Y',sets],[],opts.d,opts.k,m.labels,opts.v5,opts.v6,opts.v7,opts.v10,opts.v11,opts.v12,extra{:});
m.bias = full([mean(Y,2);mean(sets,1)'])-m.shared'*m.center';
m.local = cell(size(m.centres,1),1);
Xt = X';
% One pass through sparse labels gathers all local supports. The order
% of equal counts remains the original label order. Bound the two dense
% sorting arrays and retain the old per-cluster path for larger grids.
grouped = opts.v11 && issparse(Y) && m.labels*numel(m.local)<=2^18;
if grouped
    assign = sparse(1:N,r,1,N,numel(m.local));
    [counts,labels] = sort(full(Y*assign),1,'descend');
    active = sum(counts>0,1);
    clear counts
end
for c=1:numel(m.local)
    if grouped
        id = find(assign(:,c));
        ix = labels(1:active(c),c);
        factorLimit = max(96,3*numel(id));
        if v13
            % Also factor moderately wide target systems. Reserve a 25%
            % margin for sparse target storage and the prefix solve.
            factorLimit = max(96,ceil(1.25*numel(id)));
        end
        if opts.v12 && numel(ix)>=factorLimit
            % Gather contiguous sparse columns before reordering labels.
            % Keep sparse targets throughout a factored local fit.
            T = Y(:,id)';
            T = T(:,ix);
        else
            T = full(Y(ix,id))';
        end
    else
        id = find(r==c);
        factorLimit = max(96,3*numel(id));
        target = Y(:,id);
        f = full(sum(target,2));
        [~,ix] = sort(f,'descend');
        ix = ix(f(ix)>0);
        T = full(target(ix,:))';
    end
    n = size(T,1);
    basis = Xt(:,id);
    factored = false;
    if n<=size(basis,1)+1
        if opts.v6
            G = cl_local_inner(basis,basis,opts.v12);
        else
            G = full(basis'*basis);
        end
        if m.map.binary
            if opts.v7
                K = G.*G;
                K = K.*K;
                G = G+K.*K;
                K = [];
            else
                G = G+G.^8;
            end
        end
        G = G+1;
        G(1:n+1:end) = G(1:n+1:end)+.25;
        % When the cell has many more active labels than examples,
        % keep a Cholesky factor and the sparse targets separately. The
        % regularization floor of .25 applies before this factorization.
        factored = opts.v7 && size(T,2)>=factorLimit && nnz(T)<.1*numel(T);
        if factored
            T = sparse(T);
            B = chol(G);
            residual = [];
        else
            T = full(T);
            B = G\T;
            residual = B;
        end
    else
        % For large cells use a linear primal fit, bounding the system
        % dimension even when k-means collapses due to repeated rows.
        T = full(T);
        A = [ones(n,1),basis'];
        G = full(A'*A);
        G(1:size(G,1)+1:end) = G(1:size(G,1)+1:end)+.25;
        B = G\(A'*T);
        residual = (T-A*B)/.25;
        basis = [];
    end
    % A two-stage chain. Fit all remaining labels conditional on the h
    % most frequent ones by a rank-h update of the same ridge system.
    h = min(opts.n,max(0,size(T,2)-1));
    if factored
        F = (B\(B'\full(T(:,1:h))))'*T;
        H = (eye(h)+F(:,1:h))\F(:,h+1:end);
    else
        H = (eye(h)+T(:,1:h)'*residual(:,1:h))\(T(:,1:h)'*residual(:,h+1:end));
    end
    D = [ones(n,1),Z(id,:)];
    m.local{c} = struct('basis',basis,'weights',B,'active',ix,'condition',H, ...
        'projection',(D'*D+.0075*eye(size(D,2)))\(D'*T));
    if factored, m.local{c}.targets = T; end
end
end
