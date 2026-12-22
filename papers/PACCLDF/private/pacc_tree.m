function parents = pacc_tree(W, maxParents)
%PACC_TREE Maximum-weight label tree with bounded Zero-MI orientation.
% W is a symmetric nonnegative matrix of pairwise label dependencies.
if nargin < 2, maxParents = 3; end
L = size(W,1);
if ~isscalar(maxParents) || maxParents < 1 || maxParents ~= floor(maxParents)
    error('PACCLDF:ParentLimit','maxParents must be a positive integer.');
end
W(1:L+1:end) = 0;
% Dense Prim traversal. On ties, retain the first attachment encountered.
free = false(L);
used = false(1,L);
used(1) = true;
cost = W(1,:);
source = ones(1,L);
for step = 2:L
    cost(used) = -Inf;
    [~,v] = max(cost);
    u = source(v);
    free(u,v) = true;
    free(v,u) = true;
    used(v) = true;
    better = ~used & (W(v,:) > cost);
    cost(better) = W(v,better);
    source(better) = v;
end

% First pass finds colliders. Immediately visit their outgoing neighbours
% to propagate each causal basin before starting the next one. Once a node
% has parents, all its other incident edges are resolved in the same visit.
% Second pass orients any undirected components from their first vertex.
tree = free;
arcs = false(L);
for pass = 1:2
    queue = 1:L;
    while ~isempty(queue)
        j = queue(1);
        queue(1) = [];
        avail = find(free(j,:));
        if isempty(avail), continue; end
        selected = [];
        if pass == 1
            fixed = find(arcs(:,j))';
            active = [fixed avail];
            if numel(active) >= 2 && maxParents > 1
                % Approximate zero using the relative threshold of the
                % original implementation. Favour less redundant parents.
                threshold = 0.2 * min(W(j,tree(j,:)));
                nearZero = W(active,active) < threshold;
                nearZero(1:numel(active)+1:end) = false;
                candidates = active(any(nearZero,1));
                if numel(candidates) >= 2
                    dep = sum(W(candidates,candidates),1);
                    [~,order] = sort(dep);
                    ranked = candidates(order);
                    ranked = ranked(free(j,ranked));
                    selected = ranked(1:min(numel(ranked),maxParents-numel(fixed)));
                end
            end
            if isempty(fixed) && isempty(selected), continue; end
        end
        arcs(selected,j) = true;
        child = avail(~arcs(avail,j)');
        arcs(j,child) = true;
        free(j,avail) = false;
        free(avail,j) = false;
        queue = [child queue]; %#ok<AGROW>
    end
end
parents = cell(1,L);
for j = 1:L
    parents{j} = reshape(find(arcs(:,j)),1,[]);
end
end
