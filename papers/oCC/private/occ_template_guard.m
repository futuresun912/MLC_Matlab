function rule = occ_template_guard(S,Y,prior,force,rule,fitY,sets,freq)
%OCC_TEMPLATE_GUARD Calibrate a label-set prior on held-out margins.
% Templates are counted only in fitY, disjoint from the scored rows.
% Lowering the cutoff can recover rare positives lost to a frequent set.
% Require an increase in validation exact match and limit the loss in
% each F1 score and in Hamming score. Retain the old rule on ties.
rule.guardSelected = false;
rule.guardDelta = zeros(1,4);
if size(S,2)<30 || size(S,1)>256 || ~any(prior>0), return; end
cached = nargin==8;
if ~cached, [sets,freq] = occ_templates(fitY); end
if isempty(freq), return; end
if isfield(rule,'allowEmpty') && rule.allowEmpty, force=false; end
c = occ_rule(rule,prior,force,0);
c.offset(prior==0) = -1;
c.sets = sets;
c.support = freq;
positive = sum(Y,2);
reference = metrics(occ_output(S,c)>=0,Y,positive);
if reference(1)==1, return; end
% Permit at most 5 extra bit errors per 100 positives and at most
% 3 extra errors per 1000 bits on the entire calibration panel.
cap = min(.003,.05*sum(positive)/numel(Y));
weight = max(5,size(Y,1)/8);
best = 0;
cutoff = rule.threshold;
offset = c.offset;
for scale=[1 .90 .80]
    c.offset = scale*offset;
    c.offset(prior==0) = -1;
    if cached
        % All six bonus trials have the same unrestricted prediction
        % and template margins. Only the support term varies.
        margin = S+c.offset;
        base = margin>=0;
        score = sets*margin;
        free = sum(max(margin,0),1);
        if c.force
            [~,id] = max(S(c.active,:),[],1);
            top = reshape(c.active(id),1,[]);
        end
    end
    for b=[.005 .01 .02 .04 .08 .16]
        if cached
            [v,id] = max(score+b*freq,[],1);
            use = v>free;
            P = base;
            if any(use), P(:,use) = sets(id(use),:)'~=0; end
            if c.force
                cols = find(~any(P,1));
                if ~isempty(cols)
                    rows = top(cols);
                    P(sub2ind(size(P),rows(:),cols(:))) = true;
                end
            end
            trial = metrics(P,Y,positive);
        else
            c.bonus = b;
            trial = metrics(occ_output(S,c)>=0,Y,positive);
        end
        gap = trial-reference;
        if gap(1)<=0 || gap(2)<-cap || min(gap(3:4))<-.0025, continue; end
        value = gap(1)+weight*gap(2)+gap(3)+gap(4);
        if value>best
            rule.guardSelected = true;
            rule.guardDelta = gap;
            rule.threshold = cutoff*scale;
            rule.bonus = b;
            best = value;
        end
    end
end
end

function s = metrics(P,Y,positive)
tp = sum(P & Y,2);
den = sum(P,2)+positive;
s = [mean(all(P==Y,1)),1-nnz(P~=Y)/numel(Y), ...
     mean(2*tp./max(1,den)),2*sum(tp)/max(1,sum(den))];
end
