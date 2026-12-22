function [s,route] = cl_fused_predict(m,X)
%CL_FUSED_PREDICT Combine the shared predictor with a single routed expert.
if isfield(m,'binaryInfo')
    info = m.binaryInfo;
    X = X(:,info.columns);
    if isfield(info,'rule')
        guard = info.rule;
        hits = full(double(X(:,guard.columns)~=0)*guard.W);
        absent = hits < guard.width;
        if isfield(guard,'tolerant')
            % A substitution must preserve at least the marker count.
            % For a duplicate-only positive prototype, require missing
            % context AND more than twice its size in known indicators.
            active = full(sum(X~=0,2));
            allow = guard.tolerant & hits==guard.width-1 & active>=guard.width;
            absent = absent & ~allow & (~guard.prototype | active>2*guard.width);
        end
        absent = absent';
    end
    if ~isempty(info.raw)
        additive = ([X ones(size(X,1),1)]*info.raw)';
    end
end
X = cl_map(X,m.map);
packed = isfield(m,'packed');
adaptive = isfield(m,'options') && isfield(m.options,'v12') && m.options.v12;
if packed
    % CLMLC_pack accepts V8 and V9 models. Keep the same product order.
    Z = X*m.projection-m.packed.offset;
    compact = true;
    lean = true;
    fast = true;
else
    Z = X*m.projection-m.center*m.projection;
    compact = isfield(m,'options') && isfield(m.options,'v6') && m.options.v6;
    lean = compact && isfield(m.options,'v7') && m.options.v7;
    fast = isfield(m,'options') && isfield(m.options,'v5') && m.options.v5;
end
% A sparse column per route avoids scanning the complete test batch
% for every cluster. Delay construction until set overrides are known.
grouped = size(Z,1)>=256 && size(m.centres,1)>=16 && ...
    isfield(m,'options') && isfield(m.options,'v11') && m.options.v11;
if packed && size(Z,1)==1
    % Scalar case of cl_nearest, including its first-centre tie break.
    [~,route] = min(m.packed.routeBias+Z*m.packed.routeCentres',[],2);
    groups = route;
else
    route = cl_nearest(Z,m.centres,compact,lean);
    if ~grouped, groups = unique(route)'; end
end
Xt = X';
if packed && issparse(X)
    s = m.packed.sharedT*Xt + m.bias;
elseif fast && issparse(X)
    % Sparse columns now correspond to observations. Each test row
    % touches only coefficient vectors for its nonzero input features.
    s = m.shared'*Xt + m.bias;
else
    s = (X*m.shared)'+m.bias;
end
if size(s,1)>m.labels && ~isempty(s)
    sets = s(m.labels+1:end,:);
    s = s(1:m.labels,:);
    [strength,idx] = max(sets,[],1);
    take = strength>=m.calibration.setThreshold;
    if packed
        sets = [];
    else
        clear sets
    end
else
    if size(s,1)>m.labels, s = s(1:m.labels,:); end
    take = false(1,size(s,2));
end
if grouped
    rows = find(~take);
    if isempty(rows)
        groups = [];
    else
        byCluster = sparse(rows,route(rows),1,numel(route),numel(m.local));
        groups = reshape(find(any(byCluster,1)),1,[]);
    end
end
for c=groups
    q = m.local{c};
    if grouped
        cols = find(byCluster(:,c));
    else
        cols = find(route==c);
        % Set replacement wins before all later decisions. If it covers
        % the complete routed group, none of its local scores can be used.
        if compact
            cols = cols(~take(cols));
            if isempty(cols), continue; end
        elseif fast && all(take(cols))
            continue
        end
    end
    blend = 0;
    if isempty(q.basis)
        a = ([ones(numel(cols),1),Xt(:,cols)']*q.weights)';
    else
        if compact
            gram = cl_local_inner(Xt(:,cols),q.basis,adaptive);
        else
            gram = full(Xt(:,cols)'*q.basis);
        end
        if m.map.binary
            % Permit interpolation near an isolated, very close neighbour.
            % Dilute this influence when there are several similar inputs.
            if lean
                strong = gram.*gram;
                strong = strong.*strong;
                strong = strong.*strong;
            else
                strong = gram.^8;
            end
            blend = min(1,max(strong,[],2).^2./max(1,sum(strong,2)))';
            gram = gram+strong;
        end
        if lean && isfield(q,'targets')
            % Solve for the routed queries before expanding to labels.
            a = ((((gram+1)/q.weights)/q.weights')*q.targets)';
        else
            a = ((gram+1)*q.weights)';
        end
    end
    b = ([ones(numel(cols),1) Z(cols,:)]*q.projection)';
    h = size(q.condition,1);
    if h>0
        lead = .6*a(1:h,:)+.4*b(1:h,:);
        a(h+1:end,:) = a(h+1:end,:)+q.condition'*(double(lead>=.425)-a(1:h,:));
    end
    local = .6*s(:,cols);
    local(q.active,:) = local(q.active,:)+.25*a+.15*b;
    local = local.*(1-blend);
    local(q.active,:) = local(q.active,:)+a.*blend;
    s(:,cols) = local;
end
s = s+(.5-m.calibration.threshold);
if any(take)
    s(:,take) = m.sets(:,idx(take));
end
if m.nonempty
    cols = find(~any(s>=.5,1));
    [~,top] = max(s(:,cols),[],1);
    s(top+(cols-1)*m.labels) = .5;
end
if isfield(m,'binaryInfo') && ~isempty(info.raw)
    s = (s+additive)/2;
    if m.nonempty
        cols = find(~any(s>=.5,1));
        [~,top] = max(s(:,cols),[],1);
        s(top+(cols-1)*m.labels) = .5;
    end
end
% Preserve the original nonempty fallback. Additional positive labels
% may qualify when they have low training support and sufficient evidence.
if isfield(m,'binaryInfo') && ~isempty(info.discount)
    s = s+m.calibration.threshold*info.discount;
end
if isfield(m,'binaryInfo') && isfield(info,'rule')
    % Suppress inconsistent extras only. Never add a positive or remove
    % every prediction from a row, including when two guards conflict.
    z = s(guard.labels,:);
    drop = absent & z>=.5;
    drop(:,sum(drop,1)>=sum(s>=.5,1)) = false;
    z(drop) = 0;
    s(guard.labels,:) = z;
end
end
