function [pred,score] = pacc_decode(channels,cal,m)
if isfield(cal,'region') && cal.region
    score = channels{4};
else
    score = cal.weights(1)*channels{1} + cal.weights(2)*channels{2} + cal.weights(3)*channels{3};
end
% Shrink the cutoff for labels with few positives, with a bounded ratio.
ratio = max(0.04,min(4,m.prior/max(eps,mean(m.prior))));
margin = score - cal.threshold * ratio.^cal.exponent;
pred = margin >= 0;
if isfield(cal,'one') && cal.one
    pred(:) = false;
    [~,at] = max(score,[],2);
    pred(sub2ind(size(score),(1:size(score,1))',at)) = true;
end
if cal.setBonus>0 && ~isempty(m.support)
    support = m.support;
    if isfield(cal,'setLift') && cal.setLift
        % Changing a rare label should cost more than changing a common one.
        margin = margin./sqrt(min(1,ratio));
        support = support + 0.5*m.lift;
    end
    % The sign of each margin maximizes the unrestricted additive score.
    % A recurring joint set may replace it only if its log-count bonus
    % pays for every changed decision. Keep the unrestricted candidate.
    for start = 1:256:size(score,1)
        rows = start:min(start+255,size(score,1));
        best = sum(max(0,margin(rows,:)),2);
        [value,id] = max(margin(rows,:)*m.sets' + cal.setBonus*support,[],2);
        use = value>best;
        if any(use), pred(rows(use),:) = full(m.sets(id(use),:))>0; end
    end
end
pred(:,m.prior==0) = false;
pred(:,m.prior==1) = true;
if m.nonempty
    ids = find(~any(pred,2));
    if ~isempty(ids)
        eligible = find(m.prior>0);
        [~,top] = max(score(ids,eligible),[],2);
        label = eligible(top);
        pred(sub2ind(size(pred),ids(:),label(:))) = true;
    end
end
end
