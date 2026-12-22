function [id,C] = cl_kmeans(X,k,compact,lean,columnwise,reuse,adaptive,stationary)
%CL_KMEANS Lloyd iterations with deterministic ties for a given RNG state.
if nargin<8, stationary = false; end
if nargin<7, adaptive = false; end
if nargin<6, reuse = false; end
if nargin<5, columnwise = false; end
if nargin<4, lean = false; end
if nargin<3, compact = false; end
n = size(X,1);
if k==1
    C = mean(X,1);
    id = ones(n,1);
    return
end
C = X(randperm(n,k),:);
% Store each projected observation contiguously for the repeated
% assignment and accumulation steps. Keep X for the rare refill path.
columnwise = columnwise && compact && lean && n>=128;
if columnwise, Xt = X'; end
reuse = reuse && compact && lean;
% Far enough into Lloyd iteration, entire clusters stop moving.
% Use the split on large grids and cap any extra double gather at 8 MiB.
stationary = stationary && reuse && n*k>=2^18 && k>=16 && numel(X)<=2^20;
old = [];
norm2 = [];
tiles = [];
prev = zeros(n,1);
for step=1:20
    moving = [];
    if stationary && ~isempty(old)
        moving = find(any(old~=C,2));
        if isempty(moving), break; end
        if numel(moving)>size(C,1)/2, moving=[]; end
    end
    if ~isempty(moving)
        % For each previous winner that stayed fixed, all other fixed
        % candidates are still dominated. Only moved rivals can win.
        moved = false(size(C,1),1);
        moved(moving) = true;
        revisit = moved(prev);
        keepRows = find(~revisit);
        if ~isempty(keepRows)
            [which,cost] = cl_nearest(X(keepRows,:),C(moving,:),true,true,true);
            rival = moving(which);
            best = partial(keepRows);
            win = cost<best | (cost==best & rival<prev(keepRows));
            id(keepRows(win)) = rival(win);
            partial(keepRows(win)) = cost(win);
        end
        % A moving winner may lose to any centre, including one at rest.
        [id(revisit),partial(revisit)] = cl_nearest(X(revisit,:),C,true,true,true);
    elseif reuse
        % Use the same row-by-centre BLAS call and tile boundaries as V9.
        % Transposed products can perturb dot products near ties.
        if adaptive && numel(X)<=2^20
            % Up to 8 MiB of projected rows, kept in the original order.
            [id,partial,tiles] = cl_nearest(X,C,true,true,true,tiles);
        else
            [id,partial] = cl_nearest(X,C,true,true,true);
        end
    elseif columnwise
        id = assign_columns(Xt,C);
    elseif compact
        % Losses are used only to reseed empty clusters. Revisit the
        % old centres only when a refill is actually needed.
        id = cl_nearest(X,C,true,lean);
    else
        [id,loss] = cl_nearest(X,C);
    end
    if isequal(id,prev), break; end
    prev = id;
    if columnwise
        % Members of each cluster appear in ascending training-row order.
        Mt = sparse(1:n,id,1,n,size(C,1));
        count = full(sum(Mt,1))';
    else
        M = sparse(id,1:n,1,size(C,1),n);
        count = full(sum(M,2));
    end
    keep = count>0;
    % Reseeding or removing a centre changes the index map. Invalidate
    % all cached winners, even if the new centre count happens to match.
    if stationary
        if all(keep), old=C; else, old=[]; end
    end
    if compact && ~all(keep)
        if reuse
            % Assignment omits the row norm, which is constant across
            % iterations. Add it back only when the refill rule needs it.
            if isempty(norm2), norm2=sum(X.^2,2); end
            loss = max(0,partial+norm2);
        else
            [~,loss] = cl_nearest(X,C,true,lean);
        end
    end
    if columnwise
        if ~all(keep), Mt = Mt(:,keep); end
        C = (Xt*Mt)'./count(keep);
    else
        C = (M(keep,:)*X)./count(keep);
    end
    % Refill empty clusters with poorly represented rows. If all distinct
    % points are already covered, compact the IDs and stop growing.
    if ~all(keep)
        remap = cumsum(keep);
        id = remap(id);
        prev = id;
        [~,order] = sort(loss,'descend');
        take = min(nnz(~keep),nnz(loss>eps(max(1,max(loss)))));
        if take>0
            C = [C;X(order(1:take),:)];
            prev(:) = 0;
        end
    end
end
% No empty model should survive a final reinitialization.
if size(C,1)>max(id)
    C = C(1:max(id),:);
end
end

function id = assign_columns(Xt,C)
% Reduce distances along contiguous columns. Use the V7 tile budget
% and evaluate all centres in their original order for first-index ties.
n = size(Xt,2);
k = size(C,1);
bias = sum(C.^2,2);
C = -2*C;
block = max(1,floor(2^16/k));
id = zeros(n,1);
for first=1:block:n
    rows = first:min(n,first+block-1);
    [~,id(rows)] = min(bias+C*Xt(:,rows),[],1);
end
end
