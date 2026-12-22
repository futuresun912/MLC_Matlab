function [map,post,nonempty] = pacc_infer(parents,base,coef,needMap)
%PACC_INFER Exact joint MAP and conditional marginals on a polytree.
% base(i,j) + y(i,parents{j}) * coef{j} is the local logit for label j.
% Optional third output maximizes the same joint mass over nonempty sets.
% Neither the unconstrained MAP nor the marginals are modified.
% The undirected skeleton must be a forest. All rows are processed together.
[n,L] = size(base);
degree = cellfun(@numel,parents);
bits = cell(1,max(degree)+2);
for d = 0:max(degree)+1
    bits{d+1} = mod(floor(bsxfun(@rdivide,(0:2^d-1)',2.^(0:d-1))),2);
end

% Factor j touches the variables [parents{j}, j]. Root this bipartite
% forest at arbitrary labels. Each factor sends one message to its nearest
% variable toward the root. Also assign a height increasing along DAG arcs.
linked = cell(1,L);
for j = 1:L
    for v = [parents{j} j]
        linked{v}(end+1) = j;
    end
end
height = zeros(1,L);
seen = false(1,L);
roots = false(1,L);
dest = zeros(1,L);
order = zeros(1,L);
count = 0;
for root = 1:L
    if seen(root), continue; end
    seen(root) = true;
    roots(root) = true;
    todo = root;
    while ~isempty(todo)
        u = todo(end);
        todo(end) = [];
        for j = linked{u}
            if dest(j) ~= 0, continue; end
            dest(j) = u;
            count = count+1;
            order(count) = j;
            vars = [parents{j} j];
            other = vars(vars ~= u);
            if any(seen(other))
                error('PACCLDF:Cycle','Exact inference requires a polytree.');
            end
            seen(other) = true;
            todo = [todo other]; %#ok<AGROW>
            height(j) = height(u) + (u ~= j);
            height(parents{j}) = height(j)-1;
        end
    end
end

% Marginals need no traceback when a calibrated decoder makes decisions.
if nargin>=4 && ~needMap && nargout==2
    map = [];
    post = marginals(parents,base,coef,bits,degree,height);
    return
end

% Max-sum. Dropping a constant per message leaves only the score of 1
% relative to 0. Retain the best configuration for each destination state.
delta = zeros(n,L);
back = cell(1,L);
if nargout > 2
    gap = -inf(n,1);
    branch = zeros(n,1);
    branchState = ones(n,1);
end
for j = order(end:-1:1)
    d = degree(j);
    u = dest(j);
    if d == 0
        delta(:,u) = delta(:,u)+base(:,j);
        continue
    end
    vars = [parents{j} j];
    states = bits{d+2};
    one = states(:,vars==u) == 1;
    z = base(:,j) + (bits{d+1}*coef{j}(:))';
    common = -log1p(exp(-abs(z)));
    % Stable log probabilities, with child=0 in the first half.
    scores = [common-max(z,0), common+min(z,0)] ...
        + delta(:,vars(vars~=u))*states(:,vars~=u)';
    [s0,a] = max(scores(:,~one),[],2);
    [s1,b] = max(scores(:,one),[],2);
    delta(:,u) = delta(:,u)+(s1-s0);
    % A factor with d parents has at most 2^d choices per destination
    % state. All supported indegrees (<=6) fit in one byte per choice.
    if d<=7
        back{j} = uint8([a b]);
    else
        back{j} = [a b];
    end
    if nargout > 2
        % At u=0, state 1 assigns zero to every outward variable.
        % Retain only the best nonzero departure over the whole forest.
        zero = find(~one);
        [value,at] = max(scores(:,zero(2:end)),[],2);
        change = value-s0 > gap;
        gap(change) = value(change)-s0(change);
        branch(change) = j;
        branchState(change) = at(change)+1;
    end
end
map = zeros(n,L);
map(:,roots) = delta(:,roots)>0;
for j = order
    if degree(j) == 0, continue; end
    u = dest(j);
    vars = [parents{j} j];
    index = back{j}((1:n)' + n*map(:,u));
    map(:,vars(vars~=u)) = bits{degree(j)+1}(index,:);
end

if nargout > 2
    nonempty = map;
    rows = find(~any(map,2));
    if ~isempty(rows)
        % Any nonempty competitor must flip a component root or break
        % from the all-zero traceback at a factor whose destination is
        % zero. At that first departure the rest of the forest can keep
        % its optimum, and the outward subtrees already have optimal
        % backpointers. One best departure therefore suffices.
        rootList = find(roots(:));
        [gain,at] = max(delta(rows,rootList),[],2);
        flip = gain >= gap(rows);
        if any(flip)
            branch(rows(flip)) = 0;
            nonempty(sub2ind([n L],rows(flip),rootList(at(flip)))) = 1;
        end
        for j = order
            if degree(j) == 0, continue; end
            u = dest(j);
            vars = [parents{j} j];
            index = back{j}(rows + n*nonempty(rows,u));
            change = branch(rows)==j;
            index(change) = branchState(rows(change));
            nonempty(rows,vars(vars~=u)) = bits{degree(j)+1}(index,:);
        end
    end
end

if nargout>=2
    post = marginals(parents,base,coef,bits,degree,height);
end
end

function post = marginals(parents,base,coef,bits,degree,height)
[n,L] = size(base);
% Sum-product simplifies to a forward pass. Conditional on the features,
% distinct parents have disjoint ancestor sets and are independent.
post = zeros(n,L);
[~,topo] = sort(height);
for j = topo
    d = degree(j);
    if d == 0
        post(:,j) = 1./(1+exp(-base(:,j)));
    else
        z = base(:,j) + (bits{d+1}*coef{j}(:))';
        mass = ones(n,1);
        for v = parents{j}
            q = post(:,v);
            mass = [mass.*(1-q), mass.*q]; %#ok<AGROW>
        end
        post(:,j) = sum(mass./(1+exp(-z)),2);
    end
end
end
