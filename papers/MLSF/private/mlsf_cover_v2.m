function keep = mlsf_cover_v2(strength,assoc,cap,weight)
% Only rows already present in the nonconstant Lasso support are eligible.
% Downweight a label after its evidence accumulates in the selected set.
p = size(assoc,1);
assert(p==numel(strength) && cap>=1 && cap<=p);
base = strength(:)+2*max(assoc,[],2);
base = base/max(eps,max(base));
A = (assoc./max(.05,max(assoc,[],1))).^2;
evidence = zeros(size(A,2),1);
keep = false(p,1);
for h=1:cap
    gain = A*(1./(1+evidence));
    gain(keep) = 0;
    peak = max(gain);
    if peak>0
        score = (1-weight)*base+weight*(gain/peak);
    else
        score = base;
    end
    score(keep) = -Inf;
    [~,i] = max(score);
    keep(i) = true;
    evidence = evidence+A(i,:)';
end
assert(nnz(keep)==cap);
end
