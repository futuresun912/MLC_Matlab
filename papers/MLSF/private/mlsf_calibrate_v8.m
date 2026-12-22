function [cal,validation,count] = mlsf_calibrate_v8(m,S,Y,base)
% Fit one-sided corrections for labels underpredicted by the pooled rule.
% S is the inner holdout score matrix. Y is used only during calibration.
cal = base;
validation = [];
count = [];
if (isfield(base,'directV6') && base.directV6) || ...
        (isfield(base,'cubic') && base.cubic) || isfield(base,'tailExponent')
    return
end
Y = logical(Y);
pos = sum(Y,2);
ratio = max(.04,min(4,m.prior/max(eps,mean(m.prior))));
cut = base.threshold*ratio.^base.exponent;
count = sum(S>=cut,2);
idx = find(pos>=4 & m.prior>0 & m.prior<1 & count<pos/2);
if isempty(idx), return; end
% Target half the validation support. Shrink the proposed change toward
% zero by adding ten pseudo-observations and never halve a threshold.
n = pos(idx);
V = S(idx,:);
ranks = sort(V,2,'descend');
k = (1:numel(idx))' + (ceil(n/2)-1)*numel(idx);
target = reshape(ranks(k),[],1);
frac = 1 - (n./(n+10)).*max(0,min(.5,1-target./cut(idx)));
extra = V<cut(idx) & V>=cut(idx).*frac;
tp = sum(extra & Y(idx,:),2);
cnt = sum(extra,2);
% An expansion improves pooled F1 if its precision exceeds half of
% current pooled F1. Also guard against very low marginal precision.
ref = mlsf_decide(m,S,base);
before = mlsf_calibration_metrics(ref,Y,pos);
validation = before;
keep = tp>0 & tp>=cnt*max(.20,before(4)/2);
if ~any(keep), return; end
trial = base;
trial.labelScale = ones(size(pos));
trial.labelScale(idx(keep)) = frac(keep);
% Apply the full decoder to include the effects of set correction,
% constant labels and the nonempty fallback in the acceptance test.
after = mlsf_calibration_metrics(mlsf_decide(m,S,trial),Y,pos);
if after(3)>before(3) && after(4)>=before(4) && ...
        after(1)>=before(1)-.005 && after(2)<=before(2)+.06
    cal = trial;
    validation = after;
end
end
