function [parents,order,edges,info]=pacc_orient(weights,Y,maxParents,alpha)
%PACC_ORIENT Maximum spanning tree followed by bounded collider selection.
% Each incoming pair must pass the marginal zero-MI test in Section 4.2.
% The significance level and resolution of conflicting tests are explicit
% implementation choices. See info.exact for the scope of the DP search.
if nargin<3, maxParents=3; end
if nargin<4, alpha=.05; end
validateattributes(Y,{'numeric','logical'},{'nonempty','2d','real','binary'});
[n,d]=size(Y);
validateattributes(weights,{'numeric'},{'size',[d d],'nonnegative','real','finite'});
validateattributes(maxParents,{'numeric'},{'scalar','positive','integer','finite','real'});
validateattributes(alpha,{'numeric'},{'scalar','real','>',0,'<=',1});
W=full(double(weights));
if any(any(abs(W-W')>64*eps(max(1,max(W(:))))))
    error('PACC:Asymmetric','Skeleton weights must be symmetric.');
end
% Dense Prim traversal follows the PACC-LDF tie rule. Retain the first
% attachment on equal weights, even across disconnected positive supports.
cost=W(1,:); cost(1)=-Inf;
prev=ones(1,d); prev(1)=0;
visit=ones(1,d);
for t=2:d
    [~,v]=max(cost);
    visit(t)=v;
    cost(v)=-Inf;
    better=W(v,:)>cost & cost>=0;
    cost(better)=W(v,better);
    prev(better)=v;
end
skeleton=[prev(2:end)' (2:d)'];
edges=skeleton;
tested=0; eligible=0; truncated=false(1,d);
dp=zeros(d,2);
% State 1 directs the previous Prim edge toward the previous vertex.
% State 2 directs it toward this vertex. For the root use state 1.
if maxParents>1 && d>=3
    % G^2 = 2 n I has an asymptotic chi-squared null law with one
    % degree of freedom for two variable binary labels. Nonrejection
    % is a heuristic for a collider, especially for rare labels.
    [mi,variable]=pacc_mi(Y);
    p=erfc(sqrt(n*mi));
    choices=cell(d,2);
    for v=visit(end:-1:1)
        kids=find(prev==v);
        if isempty(kids), continue; end
        nb=kids;
        if prev(v)>0, nb=[prev(v) kids]; end
        m=numel(nb);
        % Start with all the child edges directed away from this node.
        % Selecting a child as a parent switches its subtree state.
        base=sum(dp(kids,2));
        change=dp(nb,1)-dp(nb,2);
        hasPrev=prev(v)>0;
        if hasPrev, change(1)=0; end
        w=W(v,nb);
        usable=variable(v) & variable(nb) & w>0;
        B=min(w,w').*p(nb,nb);
        B(p(nb,nb)<alpha | ~(usable & usable'))=0;
        B(1:m+1:end)=0;
        tested=tested+nnz(usable)*(nnz(usable)-1)/2;
        eligible=eligible+nnz(B)/2;
        [gain,pick,truncated(v)]=incoming(B,change,hasPrev,maxParents);
        dp(v,:)=base+gain;
        for s=1:2
            selected=nb(pick{s});
            choices{v,s}=selected(selected~=prev(v));
        end
    end
    % Decode the DP backpointers. Row j-1 of the skeleton belongs to
    % vertex j, regardless of the order in which Prim attached it.
    state=2*ones(1,d); state(1)=1;
    for v=visit
        reverse=choices{v,state(v)};
        state(reverse)=1;
        edges(reverse-1,:)=edges(reverse-1,[2 1]);
    end
end
parents=cell(1,d);
adj=false(d,d);
if d>1, adj(sub2ind([d d],edges(:,1),edges(:,2)))=true; end
for v=1:d
    parents{v}=reshape(find(adj(:,v)),1,[]);
end
degree=sum(adj,1);
info=struct('skeleton',skeleton,'score',dp(1,1),'tested',tested, ...
    'eligible',eligible,'exact',~any(truncated),'truncated',find(truncated), ...
    'maxIndegree',max(degree),'colliders',find(degree>1));
order=zeros(1,d);
for t=1:d
    v=find(degree==0,1);
    order(t)=v;
    degree(v)=-1;
    degree(adj(v,:))=degree(adj(v,:))-1;
end
end

function [gain,pick,truncated]=incoming(B,change,hasPrev,limit)
% Compatible parent sets are cliques of B>0. Reward an incoming pair
% by its weaker edge weight times its marginal independence p-value.
% Test all feasible singletons and pairs, then maximize over the last
% vertex of every triangle in bounded blocks, without storing triples.
m=size(B,1);
gain=[0 0]; pick={[],[]}; truncated=false;
[best,i]=max(change);
if best>0, gain(1)=best; pick{1}=i; end
[u,v]=find(triu(B>0,1));
if isempty(u), return; end
value=change(u)+change(v)+B(sub2ind([m m],u,v));
update([u v],value);
if limit<3 || m<3, return; end
% The previous Prim vertex, when present, has index 1 and can be
% included only as the first member of any ordered parent set.
step=max(1,floor(2^17/m));
R=triu(B,1); R(R==0)=-Inf;
for first=1:step:numel(u)
    rows=first:min(first+step-1,numel(u));
    [extra,last]=max(R(u(rows),:)+R(v(rows),:)+change',[],2);
    update([u(rows) v(rows) last],value(rows)+extra);
end
if limit<4 || m<4, return; end
% Larger caps can require a combinatorial number of cliques. Limit
% only the 4+ parent sets to 16 promising candidates at large hubs.
ids=find(sum(B>0,2)>=3);
if numel(ids)>16
    quality=change(ids)+sum(B(ids,:),2);
    if hasPrev, quality(ids==1)=Inf; end
    [~,ix]=sort(quality,'descend');
    ids=sort(ids(ix(1:16))); truncated=true;
end
for k=4:min(limit,numel(ids))
    groups=nchoosek(ids(:)',k);
    val=sum(reshape(change(groups),size(groups)),2);
    for a=1:k-1
        for b=a+1:k
            val=val+R(sub2ind([m m],groups(:,a),groups(:,b)));
        end
    end
    if all(val==-Inf), break; end
    update(groups,val);
end
    function update(groups,values)
        which=1+(hasPrev & groups(:,1)==1);
        for state=1:2
            subset=find(which==state);
            if isempty(subset), continue; end
            [best,pos]=max(values(subset));
            if best>gain(state)
                gain(state)=best;
                pick{state}=groups(subset(pos),:);
            end
        end
    end
end
