function cal = mlsf_calibrate_v9(m,S,Y,base,before,count)
% Tighten cutoffs only when the training holdout shows excess predictions.
% Reuse the V8 decoder metrics if it has already evaluated this rule.
cal = base;
% Empty counts signal an incompatible V8 decoder (direct, cubic or tail).
if isempty(count), return; end
Y = logical(Y);
pos = sum(Y,2);
ratio = max(.04,min(4,m.prior/max(eps,mean(m.prior))));
cut = base.threshold*ratio.^base.exponent;
active = m.prior>0 & m.prior<1;
if isfield(base,'labelScale')
    % Leave the V8 recall adjustments untouched.
    active = active & base.labelScale==1;
end
idx = find(active & count>=5 & count>1.25*pos);
if isempty(idx), return; end
if isempty(before)
    before = mlsf_calibration_metrics(mlsf_decide(m,S,base),Y,pos);
end
V = S(idx,:);
T = Y(idx,:);
P = V>=cut(idx);
% Removing predictions improves F1 if the precision of the removed
% predictions is below half of F1. Demand a half-hit safety margin for
% both the individual label and the pooled F1 estimate.
limit = min(before(4)/2,sum(P & T,2)./(pos(idx)+count(idx)));
best = .5*ones(size(idx));
scale = ones(size(idx));
for factor=[1.1 1.2 1.3]
    removed = P & V<cut(idx)*factor;
    gain = limit.*sum(removed,2)-sum(removed & T,2);
    keep = gain>best;
    best(keep) = gain(keep);
    scale(keep) = factor;
end
if ~any(scale>1), return; end
trial = base;
trial.v9Scale = ones(size(pos));
trial.v9Scale(idx) = scale;
% Exact checks include interactions with frequent sets and forced positives.
after = mlsf_calibration_metrics(mlsf_decide(m,S,trial),Y,pos);
if after(2)<before(2) && all(after([1 3 4])>=before([1 3 4]))
    cal = trial;
end
end
