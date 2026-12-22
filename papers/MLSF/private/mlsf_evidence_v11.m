function h = mlsf_evidence_v11(m,X,Y)
%MLSF_EVIDENCE_V11 Bernoulli likelihood ratios on the existing direct masks.
% Both class rates shrink to the same background rate. This bounds the
% influence of columns absent from a small positive class. Store no rows.
[n,d]=size(X);
L=size(Y,1);
cached=isfield(m,'trainCounts');
if cached
    total=m.trainCounts.total;
else
    total=full(sum(X,1));
end
background=(total+.5)/(n+1);
h.bias=zeros(L,1);
h.coef=cell(size(m.groups));
alpha=sqrt(n);
for j=1:numel(m.groups)
    labels=m.groups{j}.labels;
    f=m.features{j};
    if isempty(f), continue; end
    assert(all(f<=d));
    if cached
        count=m.trainCounts.joint(labels,f);
    else
        count=full(Y(labels,:)*X(:,f));
    end
    pos=sum(Y(labels,:),2);
    pseudo=alpha*background(f);
    a=(count+pseudo)./(pos+alpha);
    b=(total(f)-count+pseudo)./(n-pos+alpha);
    neg=log1p(-a)-log1p(-b);
    h.coef{j}=(log(a)-log(b)-neg)';
    h.bias(labels)=sum(neg,2)+log((pos+.5)./(n-pos+.5))/.7;
end
end
