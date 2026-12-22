function rule = occ_prevalence_v9(S,Y,prior,force,rule,sets,support)
%OCC_PREVALENCE_V9 Adjust decision cutoffs from training-only counts.
% Keep the global rule for small panels and fixed or unseen labels.
% Use the decoded decisions to include the label-set and forced-top
% effects. Shrink noisy counts towards the prevalence used for fitting.
[L,n] = size(Y);
if n<30 || L>256 || ~any(prior>0), return; end
if isfield(rule,'allowEmpty') && rule.allowEmpty, force=false; end
c = occ_rule(rule,prior,force,0);
c.offset(prior==0) = -1;
c.sets = sets;
c.support = support;
predicted = sum(occ_output(S,c)>=0,2);
target = .75*n*prior + .25*sum(Y,2);
% Ten pseudo-observations damp the shift for rare labels. Raising
% cutoffs more strongly than lowering them discourages false positives.
difference = (predicted-target)./(predicted+target+10);
shift = .16*max(difference,0) + .04*min(difference,0);
shift(prior==0 | prior==1) = 0;
rule.cutoffShift = shift;
end
