function rule = occ_balance_v12(S,Y,prior,rule)
%OCC_BALANCE_V12 Shrink sparse-label cutoff changes on validation data.
% Evaluate the marginal effect of moving one label at a time before
% template/nonempty overrides. Count only bits in the search interval.
[L,n] = size(Y);
if L<2 || n<128 || ~any(prior>0 & prior<1), return; end
if ~isfield(rule,'cutoffShift'), rule.cutoffShift=zeros(L,1); end
c = occ_rule(rule,prior,false,0);
cut = -c.offset+max(rule.cutoffShift,.5*c.offset);
cut(prior<=0 | prior>=1) = Inf;
pred = S>=cut;
pred(prior==1,:) = true;
positive = sum(Y,2);
tp = sum(pred & Y,2);
den = sum(pred,2)+positive;
errors = sum(pred~=Y,1);
base = 2*tp./max(1,den);
total = max(1,sum(positive));
micro = 2*sum(tp)/max(1,sum(den));
best = zeros(L,1);
change = best;
id = find(S>=.5*cut & S<2*cut);
if isempty(id), return; end
[row,col] = ind2sub([L,n],id(:));
% Credit an exact recovery only when all other labels are correct.
truth = double(Y(id(:)));
direction = 1-2*double(pred(id(:)));
recover = (direction.*(2*truth-1)>0);
exact = double(recover & errors(col)'==1)-double(errors(col)'==0);
values = S(id(:));
for factor=[.85 1.2 .7 1.5 .5 2]
    moved = (values>=factor*cut(row))~=pred(id(:));
    if ~any(moved), continue; end
    j = row(moved);
    delta = direction(moved);
    count = accumarray(j,1,[L 1]);
    dTP = accumarray(j,delta.*truth(moved),[L 1]);
    dEM = accumarray(j,exact(moved),[L 1]);
    dPred = sign(1-factor)*count;
    dMacro = 2*(tp+dTP)./max(1,den+dPred)-base;
    dMicro = (2*dTP-micro*dPred)./max(1,sum(den)+dPred);
    % Measure all gains in equivalent corrected bits. Dampen the
    % influence of a single exact-set change on high-cardinality rows.
    gain = (2*dTP-dPred)+min(4,1.5*total/n)*dEM+ ...
        total*(dMicro+dMacro/L)-sqrt(count)-2*abs(log(factor));
    take = gain>best & positive>=2;
    best(take) = gain(take);
    change(take) = (factor-1)*cut(take);
end
rule.balanceAdjustment = change;
rule.cutoffShift = rule.cutoffShift+change;
end
