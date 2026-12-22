function rule = occ_cutoffs_v11(S,Y,prior,rule,equalCost)
%OCC_CUTOFFS_V11 Regularized threshold adjustments on validation responses.
% Search around the existing cutoff. Keep the sum of the two error
% weights at five to preserve the strength of the evidence penalty.
% Default 2*FP+3*FN favors recall. Equal cost uses 2.5*(FP+FN).
fp = 2;
if nargin>=5 && equalCost, fp=2.5; end
if size(S,2)<128 || ~isfield(rule,'cutoffShift'), return; end
c = occ_rule(rule,prior,false,0);
old = -c.offset+rule.cutoffShift;
best = zeros(size(prior));
change = best;
P0 = S>=old;
% Relative to P0, only changed bits affect the empirical cost.
for step=[.025 -.025 .05 -.05 .1 -.1 .15 -.15 .20]
    P = S>=old+step;
    flips = sum(P~=P0,2);
    gain = sum((P0-P).*(fp-5*Y),2)-sqrt(flips)-10*abs(step);
    take = gain>best & old+step>=.05 & old+step<=.55 & prior>0 & prior<1;
    best(take) = gain(take);
    change(take) = step;
end
rule.cutoffShift = rule.cutoffShift+change;
rule.costAdjustment = change;
end
