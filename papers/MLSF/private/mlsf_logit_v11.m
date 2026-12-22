function Z = mlsf_logit_v11(m,h,X)
%MLSF_LOGIT_V11 Temper the independent feature likelihood for dependence.
if isfield(m,'packed') && isfield(m.packed,'evidence') && issparse(X) && all(nonzeros(X)==1)
    % Zero outside each group's sorted mask. Accumulate in feature order.
    Z=.7*(m.packed.evidence*double(X)'+h.bias);
    return
end
Z=zeros(numel(m.prior),size(X,1));
for j=1:numel(m.groups)
    id=m.groups{j}.labels;
    if isempty(h.coef{j})
        p=min(1-eps,max(eps,m.prior(id)));
        Z(id,:)=repmat(log(p./(1-p)),1,size(X,1));
    else
        Z(id,:)=.7*(full(double(X(:,m.features{j}))*h.coef{j})'+h.bias(id));
    end
end
end
