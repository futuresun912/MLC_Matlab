function [base,coef] = pacc_logits(node,Xtest)
%PACC_LOGITS Conditional logit for label j is base(:,j) + Y(:,pa{j})*coef{j}.
base = bsxfun(@plus,full(Xtest*node.beta),node.bias);
coef = node.coef;
end
