function [a,X] = cl_markers(X,Y,v8,v9)
%CL_MARKERS Derive an auxiliary positive-evidence rule from training data.
% This helper only receives binary feature matrices.
if nargin<4, v9 = false; end
a.width = size(X,2);
a.columns = find(any(X,1));
if isempty(a.columns)
    % Retain one placeholder to support a zero-dimensional signal.
    a.columns = 1;
end
X = X(:,a.columns);
if nnz(X)<.15*numel(X), X = sparse(X); end
a.raw = [];
a.discount = [];
n = size(X,1);
count = full(sum(Y,2));
if nnz(sum(Y,1)>1)>n/2
    ratio = (count+2)/(mean(count)+2);
    a.discount = min(.2,max(0,1-ratio.^.1));
    a.discount(count==0) = 0;
end
% A marker must occur at least twice and never occur without its label.
% Only trust this rule if it recovers at least half the positive labels.
if n<4 || nnz(Y)==0 || size(X,2)>=n, return; end
freq = full(sum(X,1))';
candidates = find(freq>=2 & freq<n);
if isempty(candidates), return; end
A = sparse(X(:,candidates));
if v8
    % Limit each dense joint-count tile to roughly 2 MiB. Stop when
    % enough training positives have a pure marker or no such coverage
    % is possible, without changing the V7 raw ridge activation rule.
    needed = ceil(nnz(Y)/2);
    remaining = nnz(Y);
    stride = max(1,floor(2^18/numel(candidates)));
    At = A';
    for first=1:stride:size(Y,1)
        cols = first:min(size(Y,1),first+stride-1);
        joint = full(At*sparse(Y(cols,:)'));
        pure = joint==freq(candidates);
        pure(:,count(cols)==n) = false;
        if any(pure(:)), needed = needed-nnz(A*sparse(double(pure))); end
        if needed<=0, break; end
        remaining = remaining-sum(count(cols));
        if needed>remaining, return; end
    end
    if needed>0, return; end
    clear joint pure
    rule = common_evidence(A,Y,count,freq(candidates),v9,X);
    if ~isempty(rule)
        rule.columns = candidates(rule.columns);
        a.rule = rule;
    end
else
    joint = full(A'*sparse(Y'));
    pure = joint==freq(candidates);
    pure(:,count==n) = false;
    if ~any(pure(:)), return; end
    [i,j] = find(pure);
    M = sparse(candidates(i),j,1,size(X,2),size(Y,1));
    if 2*nnz(X*M)<nnz(Y), return; end
end
% A raw linear auxiliary term preserves the additive effect of
% indicators even when many are active in the same row. Pure rules
% only trigger this fit and never directly set test decisions.
Z = [X ones(n,1)];
G = full(Z'*Z);
G(1:size(G,1)+1:end) = G(1:size(G,1)+1:end)+.1;
a.raw = G\full(Z'*Y');
end

function rule = common_evidence(A,Y,count,freq,v9,X)
% A conjunction must agree with the full training label. Exclude
% one-example coincidences and ubiquitous columns. V9 also checks for
% pure markers whose entire positive support is a single repeated row.
rule = [];
n = size(A,1);
labels = find(count>=2 & count<=sqrt(n));
if isempty(labels) || size(A,2)<2, return; end
[i,j,val] = find(A'*sparse(Y(labels,:)'));
common = val==count(labels(j));
exact = false(numel(labels),1);
exact(j(common & freq(i)==val)) = true;
keep = common & freq(i)<=n/2;
if ~v9, keep = keep & ~exact(j); end
if ~any(keep), return; end
W = sparse(i(keep),j(keep),1,size(A,2),numel(labels));
width = full(sum(W,1));
ids = find(width>=2);
if v9 && ~isempty(ids)
    % Each positive has at least "width" active indicators. Equality
    % of their sum to count*width proves identical rows without sorting.
    test = ids(exact(ids));
    if ~isempty(test)
        total = full(Y(labels(test),:)*sum(X,2));
        repeated = false(size(exact));
        repeated(test) = total==count(labels(test)).*reshape(width(test),[],1);
        ids = ids(~exact(ids) | repeated(ids));
    end
end
if isempty(ids), return; end
% A shared indicator is one on every positive row. Equality of the
% total count of matching rows therefore also rules out false hits.
[~,lab,hits] = find(A*W(:,ids));
wanted = reshape(width(ids),[],1);
hit = hits==wanted(lab);
support = accumarray(lab(hit),1,[numel(ids),1]);
valid = support==count(labels(ids));
if v9
    % A one-short match can only be a negative. Require a clean margin
    % before allowing one indicator to be replaced at prediction time.
    near = false(size(wanted));
    near(lab(hits==wanted(lab)-1)) = true;
    tolerant = ~near & wanted>=3 & ~exact(ids);
end
ids = ids(valid);
if isempty(ids), return; end
columns = find(any(W(:,ids),2));
rule = struct('columns',columns,'W',W(columns,ids), ...
              'width',width(ids),'labels',labels(ids));
if v9
    rule.tolerant = reshape(tolerant(valid),1,[]);
    rule.prototype = reshape(exact(ids),1,[]);
end
end
