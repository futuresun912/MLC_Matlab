function S = occ_response(q,X,cut)
% Batched direct scores, then sequential propagation through the chosen DAG.
% Optional bounded plug-in estimate in place of a hard parent bit.
% Both the validation and deployment paths evaluate the same recurrence.
soft = isfield(q,'softParents') && q.softParents;
fast = isfield(q,'v8') && q.v8;
if fast && isequal(q.columns,1:size(X,2))
    Z = double(X);
else
    Z = double(X(:,q.columns));
end
if ~isempty(q.center), Z = max(-5,min(5,(full(Z)-q.center)./q.scale)); end
if q.kernel
    S = repmat(q.bias,1,size(X,1));
    for j=q.order
        f = q.features{j};
        if isempty(f), continue; end
        K = occ_kernel(Z(:,f),q.landmarks(:,f),fast);
        S(j,:) = S(j,:)+(K*q.W(:,j))';
    end
else
    if nnz(Z)<.18*numel(Z), Z = sparse(Z); end
    if isfield(q,'v7') && q.v7
        % Keep each label contiguous until all decisions have propagated.
        if isfield(q,'linearT')
            % For each nonzero in a sparse test row, the corresponding
            % label weights are contiguous in memory. Keep the selected
            % feature order and the original parent accumulation order.
            if issparse(Z)
                S = full(q.linearT*Z')'+q.bias';
            else
                S = Z*q.linearT'+q.bias';
            end
        elseif issparse(Z) && isfield(q,'v10') && q.v10
            % Use the packed multiplication order for sparse validation
            % rows as well. Do not keep a second weight matrix in q.
            S = full(q.W'*Z')'+q.bias';
        else
            S = full(Z*q.W)+q.bias';
        end
        if isfield(q,'slopeChange')
            S = S+abs(Z)*q.slopeChange;
        end
        if isfield(q,'cosineWeight')
            r=q.cosineRadius;
            gain=sqrt(2*r./(r+full((Z.^2)*q.cosineMask)));
            S=S+gain.*full(Z*q.cosineWeight);
        end
        if isfield(q,'meanLength')
            if isfield(q,'linearT')
                mask=double(q.linearT~=0);
            else
                mask=double(q.W'~=0);
            end
            length2=full(mask*(Z'.^2))';
            r=q.meanLength;
            S=S.*sqrt(1.5*r./(.5*r+length2));
        end
        T = zeros(size(S));
        for j=q.order
            a = q.parents{j};
            if ~isempty(a), S(:,j) = S(:,j)+T(:,a)*q.effects{j}; end
            if soft
                T(:,j) = max(0,min(1,S(:,j)));
            else
                T(:,j) = S(:,j)>=cut;
            end
        end
        S = S';
        return
    end
    S = full(Z*q.W)'+q.bias;
end
% A label may be used by many later nodes. Evaluate its hard decision
% only once, storing adjacent examples contiguously to speed retrieval.
if isempty(S), return; end
T = zeros(size(S,2),size(S,1));
for j=q.order
    a = q.parents{j};
    if ~isempty(a)
        S(j,:) = S(j,:)+q.effects{j}'*T(:,a)';
    end
    if soft
        T(:,j) = max(0,min(1,S(j,:)'));
    else
        T(:,j) = S(j,:)'>=cut;
    end
end
end
