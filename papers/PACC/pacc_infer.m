function [Y,logmap,marginal,logZ]=pacc_infer(parents,tables)
%PACC_INFER Exact joint MAP for binary polytrees, with optional marginals.
% [Y,L] = pacc_infer(parents,tables) maximizes the joint probability
% independently for each row and returns its natural logarithm in L.
% parents{j} lists the one-based indices of the parents of label j.
% tables{j} is N x 2^K, with the conditional log odds of label j being 1.
% A parent assignment b selects column 1 + sum(b .* 2.^(0:K-1)).
% [Y,L,P,logZ] also runs sum-product. P(:,j) is Pr(Y_j=1|X).
% The computed log partition should be close to zero for normalized CPTs.
% MAP uses max-sum on the factor forest. Ties choose the first local
% packed assignment. For MAP among nonempty sets see pacc_nonempty.
if nargout>=3
    [Y,logmap,marginal,logZ]=pacc_bp(parents,tables,false);
else
    [Y,logmap]=pacc_bp(parents,tables,false);
end
end
