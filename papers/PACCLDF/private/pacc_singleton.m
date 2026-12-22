function [one,probs] = pacc_singleton(parents,base,coef)
% Relative log probabilities for exactly one active label.
scores=base;
for j=1:numel(parents)
    pa=parents{j};
    if isempty(pa), continue; end
    z=base(:,j);
    scores(:,pa)=scores(:,pa)+softplus(z)-softplus(z+coef{j}(:)');
end
[n,L]=size(scores);
[peak,id]=max(scores,[],2);
one=false(n,L);
one(sub2ind([n L],(1:n)',id))=true;
if nargout>1
    weights=exp(scores-peak);
    probs=weights./sum(weights,2);
end
end
function y=softplus(x)
y=max(x,0)+log1p(exp(-abs(x)));
end
