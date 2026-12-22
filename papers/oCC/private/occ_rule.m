function m = occ_rule(rule,prior,force,base)
%OCC_RULE Recompute prior offsets after the full training refit.
ratio = max(.04,min(4,prior/max(eps,mean(prior))));
m = rule;
m.offset = base-rule.threshold*ratio.^rule.exponent;
m.offset(prior==0 | prior==1) = 0;
m.active = find(prior>0);
% Keep scalar logical flags dense for MAT-v7 round trips in Octave.
m.force = full(force);
end
