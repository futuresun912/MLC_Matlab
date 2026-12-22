function R = mlsf_rank_apply(m,S,h)
%MLSF_RANK_APPLY Return raw scores when no training holdout was available.
R = S;
if ~isfield(m,'ranking'), return; end
r = m.ranking;
z=r.intercept+r.slope.*(S-r.center);
if nargin>2, z=(1-m.decision.mix)*z+m.decision.mix*h; end
R = 1./(1+exp(-z));
R(m.prior==0,:) = 0;
R(m.prior==1,:) = 1;
end
