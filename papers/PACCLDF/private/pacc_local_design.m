function design = pacc_local_design(X,Y,limit,finalRows)
% Select the family on inner fit rows only. Keep it fixed at refit.
design.linear = all(X(:)==0 | X(:)==1) || ...
    (min(X(:))>=0 && nnz(X)<.12*numel(X));
design.stumps = false;
design.prototype = false;
if ~design.linear
    spreads = std(X,0,1);
    design.prototype = std(log(spreads(spreads>0)))<.25 && mean(sum(Y,2)==1)>.20;
    design.stumps = finalRows<=min(768,limit) && mean(~any(Y,2))>.10;
end
end
