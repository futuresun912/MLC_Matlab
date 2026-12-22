function [Y,logmap,marginal,logZ]=pacc_bp(parents,tables,requirePositive)
%PACC_BP Shared engine for joint MAP with or without an empty-set constraint.
% Each conditional is a factor connected to its label and all its parents.
% Contracting the label-factor pairs gives the undirected skeleton. Thus
% the factor graph is a forest exactly when that skeleton is a forest.
% The traversal root is unrelated to the directions of the classifier DAG.
% A factor maximizes jointly over all its other neighbors, which is
% necessary at colliders. Ties use the first packed assignment.
if ~iscell(parents) || ~isvector(parents) || isempty(parents) || ...
        ~iscell(tables) || ~isvector(tables) || numel(parents)~=numel(tables)
    error('PACC:Input','Supply equally sized nonempty cell vectors.');
end
d=numel(parents);
n=size(tables{1},1);
scope=cell(1,d);
incident=cell(1,d);
width=1;
for j=1:d
    p=parents{j};
    if ~isnumeric(p) || ~isreal(p) || (~isvector(p) && ~isempty(p))
        error('PACC:Parent','Use a numeric index vector for each parent list.');
    end
    p=reshape(full(double(p)),1,[]);
    if any(~isfinite(p) | p<1 | p>d | p~=fix(p) | p==j) || ...
            (numel(p)>1 && any(diff(sort(p))==0))
        error('PACC:Parent','Invalid, repeated or self parent at label %d.',j);
    end
    A=tables{j};
    if ~isnumeric(A) || ~ismatrix(A) || ~isreal(A) || size(A,1)~=n || ...
            size(A,2)~=2^numel(p) || any(~isfinite(A(:)))
        error('PACC:Table','Expected finite N-by-2^K log odds at label %d.',j);
    end
    width=max(width,size(A,2));
    scope{j}=[p j];
    for v=scope{j}, incident{v}(end+1)=j; end
end
[order,roots,up,down,stride]=traverse(scope,incident);
sums=nargout>=3;
Y=false(n,d);
logmap=zeros(n,1);
if sums
    marginal=zeros(n,d);
    logZ=zeros(n,1);
end
% Keep temporary states proportional to the widest local table and the
% number of labels. Neither dimension depends on the joint state count.
batch=max(1,min(4096,floor(2^20/(d+width))));
for first=1:batch:n
    rows=first:min(n,first+batch-1);
    [yy,ll,pp,zz]=solve(tables,rows,order,roots,up,down,stride,sums,requirePositive);
    Y(rows,:)=yy;
    logmap(rows)=ll;
    if sums
        marginal(rows,:)=pp;
        logZ(rows)=zz;
    end
end
end

function [order,roots,up,down,stride]=traverse(scope,incident)
d=numel(scope);
up=zeros(1,d); down=cell(1,d); stride=zeros(1,d);
order=zeros(1,d); used=0;
seen=false(1,d); roots=false(1,d);
queue=zeros(1,d);
for r=1:d
    if seen(r), continue; end
    roots(r)=true; seen(r)=true;
    head=1; tail=1; queue(1)=r;
    while head<=tail
        v=queue(head); head=head+1;
        for j=incident{v}
            if up(j)~=0, continue; end
            f=scope{j};
            next=f(f~=v);
            if any(seen(next))
                error('PACC:Cycle','The underlying undirected graph must be a forest.');
            end
            used=used+1; order(used)=j; up(j)=v; down{j}=next;
            stride(j)=2^(find(f==v,1)-1);
            seen(next)=true;
            queue(tail+(1:numel(next)))=next;
            tail=tail+numel(next);
        end
    end
end
roots=find(roots);
end

function [Y,L,P,Z]=solve(tables,rows,order,roots,up,down,stride,sums,requirePositive)
d=numel(order); n=numel(rows);
score=cell(1,d); choice=cell(1,d);
Y=false(n,d); L=zeros(n,1);
if requirePositive
    % If the unconstrained traceback is all zero, any admissible solution
    % must first differ at a root or at a factor with separator zero.
    % The optimum can keep all other branches at their unconstrained
    % values. Track the best such deviation in the same upward pass.
    empty=true(n,1);
    gain=-Inf(n,1);
    pivot=zeros(n,1);
    alternate=zeros(n,1);
end
if sums
    mass=cell(1,d); posterior=cell(1,d);
    P=zeros(n,d); Z=zeros(n,1);
else
    P=[]; Z=[];
end
for j=order(end:-1:1)
    v=up(j); kids=down{j};
    z=full(double(tables{j}(rows,:)));
    % Evaluate both log probabilities directly, even at saturated logits.
    tail=log1p(exp(-abs(z)));
    local=[-max(z,0)-tail, min(z,0)-tail];
    if isempty(kids)
        msg=local;
        if sums, prob=exp(local); end
    else
        % Insert the separator bit v into all packed assignments of kids.
        pat=0:size(z,2)-1;
        a=1+pat+stride(j)*floor(pat/stride(j));
        left=local(:,a); right=local(:,a+stride(j));
        if sums
            p0=exp(left); p1=exp(right);
        end
        for h=1:numel(kids)
            u=kids(h);
            if isempty(score{u}), continue; end
            ix=1+mod(floor(pat/2^(h-1)),2);
            add=score{u}(:,ix);
            left=left+add; right=right+add;
            score{u}=[];
            if sums
                weight=mass{u}(:,ix);
                p0=p0.*weight; p1=p1.*weight;
                mass{u}=[];
            end
        end
        [l,il]=max(left,[],2);
        [r,ir]=max(right,[],2);
        msg=[l r]; choice{j}=[il-1 ir-1];
        if requirePositive
            empty=empty & il==1;
            [val,alt]=max(left(:,2:end),[],2);
            delta=val-l;
            take=delta>gain;
            gain(take)=delta(take);
            pivot(take)=j;
            % Column two encodes the first nonzero packed assignment.
            alternate(take)=alt(take);
        end
        if sums
            prob=[sum(p0,2),sum(p1,2)];
            % An underflowed separator event has zero posterior mass.
            den=prob; den(den==0)=1;
            for h=1:numel(kids)
                hi=mod(floor(pat/2^(h-1)),2)==1;
                % Keep both tails to avoid subtracting from one.
                posterior{kids(h)}=[sum(p0(:,~hi),2),sum(p0(:,hi),2), ...
                    sum(p1(:,~hi),2),sum(p1(:,hi),2)]./den(:,[1 1 2 2]);
            end
        end
    end
    if isempty(score{v})
        score{v}=msg;
        if sums, mass{v}=prob; end
    else
        score{v}=score{v}+msg;
        if sums, mass{v}=mass{v}.*prob; end
    end
end
for v=roots
    s=score{v}; Y(:,v)=s(:,2)>s(:,1);
    L=L+max(s,[],2);
    if requirePositive
        empty=empty & ~Y(:,v);
        delta=s(:,2)-s(:,1);
        take=delta>gain | pivot==0;
        gain(take)=delta(take);
        pivot(take)=-v;
    end
    if sums
        normv=sum(mass{v},2);
        Z=Z+log(normv);
        mass{v}=mass{v}./normv;
        P(:,v)=mass{v}(:,2);
    end
end
if requirePositive
    L(empty)=L(empty)+gain(empty);
    pivot(~empty)=0;
    for v=roots, Y(pivot==-v,v)=true; end
end
% Trace back a single consistent joint assignment. Local marginal modes
% can disagree with this assignment even when their probabilities are exact.
base=(1:n)';
for j=order
    kids=down{j};
    if isempty(kids), continue; end
    v=up(j);
    state=choice{j}(base+n*Y(:,v));
    if requirePositive
        take=pivot==j;
        state(take)=alternate(take);
    end
    Y(:,kids)=mod(floor(state(:)./2.^(0:numel(kids)-1)),2)~=0;
    if sums
        for u=kids
            q=posterior{u};
            mass{u}=mass{v}(:,1).*q(:,1:2)+mass{v}(:,2).*q(:,3:4);
            P(:,u)=mass{u}(:,2);
        end
    end
end
end
