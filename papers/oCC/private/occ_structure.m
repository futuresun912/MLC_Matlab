function [order,parents,features] = occ_structure(X,Y,opts,H)
%OCC_STRUCTURE Optimize chain order, then choose parents and input columns.
% X and Y both use one example per row. Index cells refer to label IDs.
if nargin<4, H=[]; end
[~,d] = size(X);
L = size(Y,2);
k = round(L*opts.k);
M = round(d*opts.M);
parents = repmat({zeros(1,0)},1,L);
features = parents;
freq = full(sum(Y,1));
active = find(freq>0 & freq<size(Y,1));
if nnz(Y)<0.15*numel(Y), Y = sparse(Y); end
if strcmp(opts.alg,'random')
    path = active(randperm(numel(active)));
elseif strcmp(opts.alg,'cos')
    path = active(occ_order(X,Y(:,active),opts.dim,opts.kmax,H));
else
    error('oCC:Order','Use cos or random for the chain order.');
end
% Constants have known predictions. They cannot predict a later label.
order = [path find(freq==0 | freq==size(Y,1))];
if isempty(path), return; end
boost = 0;
mix = 0;
if isfield(opts,'orderBoost') && strcmp(opts.alg,'cos'), boost = opts.orderBoost; end
if isfield(opts,'conditionalWeight'), mix = opts.conditionalWeight; end
if boost>0 || (mix>0 && M>0 && M<d)
    [Zxy,R,ease] = occ_assoc_v2(X,Y,H);
    if boost>0
        path = occ_reorder_v2(path,R,ease,boost);
        order = [path reshape(find(freq==0 | freq==size(Y,1)),1,[])];
    end
end
% The opt-in large-label preset skips the quadratic CMI refinement.
% Stable descending sorts break ties by prefix order or input column.
rankOnly = isfield(opts,'enhance') && opts.enhance && (numel(path)>=64 || ...
    (isfield(opts,'v4') && opts.v4 && nnz(X)==nnz(X==1)));
cache = isfield(opts,'v12') && opts.v12 && ~isempty(H) && size(X,1)<=2^24;
if k>0 && k<numel(path)-1
    if cache
        labelMI = occ_mi(Y,Y,H(d+1:end,d+1:end));
    else
        labelMI = occ_mi(Y,Y);
    end
end
if M>0 && M<d
    Z = occ_disc(X);
    if nnz(Z)<0.15*numel(Z), Z = sparse(Z); end
    if cache
        featureMI = occ_mi(Z,Y,H(1:d,d+1:end));
    else
        featureMI = occ_mi(Z,Y);
    end
end
for i=1:numel(path)
    j = path(i);
    if k>=i-1
        parents{j} = path(1:i-1);
    elseif k>0
        prev = path(1:i-1);
        if rankOnly
            [~,idx] = sort(labelMI(prev,j),'descend');
            parents{j} = prev(idx(1:k));
        else
            idx = choose(k,Y,prev,Y(:,j),labelMI(prev,j),Y,[]);
            parents{j} = prev(idx);
        end
    end
    if M>=d
        features{j} = 1:d;
    elseif M>0
        relevance = featureMI(:,j);
        if mix>0 && M>0 && M<d && ~isempty(parents{j})
            relevance = occ_rank_v2(relevance,Zxy,R,j,parents{j},mix);
        end
        if rankOnly
            [~,idx] = sort(relevance,'descend');
            features{j} = reshape(idx(1:M),1,[]);
        else
            features{j} = choose(M,Z,1:d,Y(:,j),relevance,Y,parents{j});
        end
    end
end
end

function selected = choose(K,X,cols,y,relevance,Y,parent)
% As in the released implementation, rank by relevance alone for K>=100.
% Smaller budgets apply the greedy CMI objective to the top 100 columns.
[~,ranked] = sort(relevance,'descend');
if K>=100 || K==1
    selected = reshape(ranked(1:K),1,[]);
    return
end
ids = ranked(1:min(100,numel(ranked)));
A = X(:,cols(ids));
score = relevance(ids);
score = score(:);
if ~isempty(parent)
    score = score + mean(occ_cmi(A,y,Y(:,parent)),2);
end
pair = occ_cmi(A,y);
chosen = ones(1,K);
extra = zeros(size(score));
for k=2:K
    last = chosen(k-1);
    score(last) = -inf;
    extra = extra + pair(:,last);
    [~,chosen(k)] = max(score+extra/(k-1));
end
selected = reshape(ids(chosen),1,[]);
end
