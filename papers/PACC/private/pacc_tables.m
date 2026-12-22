function T=pacc_tables(model,Z,mode)
% Conditional log odds for every assignment of the parents.
base=Z*model.node.W+model.node.b;
enhanced=strcmp(mode,'enhanced');
if enhanced
    aux=model.aux;
    evidence=pacc_auxpredict(aux,Z);
    [mix,cut]=pacc_policy(aux,model.prior);
end
T=cell(1,model.labels);
for j=1:model.labels
    r=numel(model.parents{j});
    z=base(:,j);
    if r
        offsets=zeros(1,2^r);
        for t=1:r
            offsets=offsets+model.node.c(t,j)*bitget(0:(2^r-1),t);
        end
        z=z+offsets;
    end
    if enhanced && model.prior(j)>0 && model.prior(j)<1
        p=mix./(1+exp(-z))+(1-mix)*evidence(:,j);
        p=min(1-1e-12,max(1e-12,p));
        z=log(p)-log1p(-p)-cut(j);
    end
    T{j}=z;
end
end
