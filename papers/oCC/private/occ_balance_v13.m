function rule=occ_balance_v13(S,Y,prior,rule,ensemble)
%OCC_BALANCE_V13 Shrink asymmetric cutoff updates for sparse responses.
% A single chain is prone to suppressing rare positives. OOB averages
% have fewer voters than the full ensemble and often favor overprediction.
% Temper the corresponding direction using the validation support.
rule=occ_balance_v12(S,Y,prior,rule);
if ~isfield(rule,'balanceAdjustment'), return; end
adjust=rule.balanceAdjustment;
rule.gridAdjustment=adjust;
c=occ_rule(rule,prior,false,0);
base=max(-.5*c.offset,-c.offset+rule.cutoffShift-adjust);
support=.5*(sum(Y,2)+size(Y,2)*prior);
rare=max(0,1-prior./max(eps,mean(prior)));
shortfall=max(0,1-sum(S>=base,2)./max(1,support));
recovery=rare.*shortfall.*(support./(support+4));
recovery(prior==0 | prior==1)=0;
if ensemble
    % Retain full adjustments on very sparse targets. In wider panels
    % temper negative shifts when OOB voters are few.
    change=adjust;
    if mean(prior)>.04
        change=adjust-.35*max(0,adjust)-.4*base.*recovery;
    elseif mean(prior)>=1/80 && sum(prior)<=4
        change=adjust-.40*min(0,adjust);
    end
else
    % With a high expected label count, small per-label changes can
    % add many false positives in aggregate. Reduce their magnitude.
    strength=min(1,sqrt(4/sum(prior)));
    change=adjust-strength*(.60*max(adjust,0)+.40*base.*recovery);
end
rule.cutoffShift=rule.cutoffShift-adjust+change;
rule.balanceAdjustment=change;
end
