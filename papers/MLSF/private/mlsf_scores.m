function [A,B] = mlsf_scores(m,X)
n = size(X,1);
A = zeros(numel(m.prior),n);
B = A;
packed = isfield(m,'packed') && issparse(X) && all(nonzeros(X)==1);
counts = ~packed && issparse(X) && isfield(m,'options') && ...
    isfield(m.options,'v13') && m.options.v13 && all(nonzeros(X)==1);
if packed
    % Squared row norms on a binary mask reduce to counts. Preserve the
    % original order of operations by scaling examples before the ridge map.
    X = double(X);
    invNorm = 1./sqrt(full(m.packed.mask*X')+m.packed.energy);
    compactDiag = exist('OCTAVE_VERSION','builtin') && n<=4096;
end
for j=1:numel(m.groups)
    q = m.groups{j};
    V = double(X(:,m.features{j}));
    if ~isfield(q,'intercept'), V = full(V); end
    if isfield(q,'hinge')
        for k=q.order
            % A numerical tie at the separating plane favors the positive class.
            p = double(V*q.hinge{k}+q.bias(k)>=-1e-9);
            A(q.labels(k),:) = p';
            V = [V p]; %#ok<AGROW>
        end
        B(q.labels,:) = A(q.labels,:);
        continue
    end
    if isfield(q,'nodes')
        for k=q.order
            if isnumeric(q.nodes{k})
                p = repmat(q.nodes{k},n,1);
            else
                p = svmpredict(zeros(n,1),V,q.nodes{k},'-q');
            end
            A(q.labels(k),:) = p';
            V = [V p]; %#ok<AGROW>
        end
        B(q.labels,:) = A(q.labels,:);
        continue
    end
    if packed
        if compactDiag
            % Octave stores a diagonal matrix as a vector.
            D = diag(invNorm(j,:));
        else
            D = sparse(1:n,1:n,invNorm(j,:),n,n);
        end
        base = full(m.packed.weights{j}*(V'*D))'+q.intercept;
    elseif isfield(q,'intercept')
        if isfield(q,'textRoot')
            if issparse(V), V=spfun(@sqrt,V); else, V=sqrt(V); end
        elseif isfield(q,'textLinear')
            if issparse(V), V=spfun(@log1p,V); else, V=log1p(V); end
        end
        if q.binary || isfield(q,'textLinear')
            if q.energy>0
                if counts && q.binary
                    den = sqrt(q.energy+full(sum(V,2)));
                else
                    den = sqrt(q.energy+full(sum(V.^2,2)));
                end
                if issparse(V)
                    V = spdiags(1./den,0,n,n)*V;
                else
                    V = V./den;
                end
            end
            F = V;
        else
            Z = max(-5,min(5,(full(V)-q.center)./q.scale))/sqrt(size(V,2));
            if isfield(q,'smooth'), Z=Z/sqrt(2); end
            F = mlsf_kernel(Z,q.centres,isfield(m,'options') && ...
                isfield(m.options,'v7') && m.options.v7);
        end
        base = full(F*q.weights)+q.intercept;
    elseif isempty(q.weights)
        base = repmat(q.prior,n,1);
    else
        if q.binary
            F = V./sqrt(q.energy+sum(V.^2,2));
        else
            Z = max(-5,min(5,(V-q.center)./q.scale))/sqrt(size(V,2));
            F = mlsf_kernel(Z,q.centres)/q.R;
        end
        base = (F-q.offset)*q.weights+q.prior;
    end
    A(q.labels,:) = base';
    if nargout<2, continue; end
    T = base(:,q.order);
    residual = zeros(size(T));
    for k=1:size(T,2)
        S = T(:,k)+residual(:,1:k-1)*q.chain(1:k-1,k);
        residual(:,k) = double(S>=.5)-T(:,k);
        B(q.labels(q.order(k)),:) = S';
    end
end
end
