function [cal,selected,cachedLogits] = mlsf_sparse_v12(m,X,Y,V,T,a,b,base)
%MLSF_SPARSE_V12 Compare a low-recall alternative on inner holdout rows.
% Use the same Lasso support per group for the two projections. The
% likelihood adds evidence from infrequent columns, while the linear
% fit carries most of the weight to temper correlated feature counts.
cal = base;
selected = [];
cachedLogits = [];
if size(T,2)<100 || size(T,1)<32 || sum(m.prior)<2 || ...
        (isfield(base,'cubic') && base.cubic) || ...
        (isfield(base,'directV6') && base.directV6) || ...
        nnz(X)>.15*numel(X) || nnz(X)~=nnz(X==1)
    return
end
T = logical(T);
pos = sum(T,2);
ref = mlsf_calibration_metrics(mlsf_decide(m,a+base.mix*(b-a),base),T,pos);
if ref(4)>=.25 || ref(2)<=1 || sum(pos)==0, return; end
h = mlsf_evidence_v11(m,X,Y);
z = mlsf_logit_v11(m,h,V);
w = .25;
S = (1-w)*a+w./(1+exp(-z));
trial = struct('threshold',.29,'exponent',.25,'mix',0,'bonus',0, ...
    'validationRows',size(T,2),'allowEmpty',true,'evidenceWeight',w);
v = mlsf_calibration_metrics(mlsf_decide(m,S,trial),T,pos);
if isfield(m,'options') && isfield(m.options,'v13') && m.options.v13
    cachedLogits=z;
    % Recover positives lost to the conservative V12 threshold. Cap the
    % increase in per-positive errors and require gains in both F1 scores.
    lower=trial;
    lower.threshold=.275;
    alt=mlsf_calibration_metrics(mlsf_decide(m,S,lower),T,pos);
    if alt(2)<=v(2)+.02 && alt(2)<ref(2) && alt(1)>=v(1)-.003 && ...
            alt(3)>=v(3) && alt(4)>v(4)
        trial=lower;
        v=alt;
    end
end
% Require fewer errors per positive and limit the cost to set accuracy
% and recall. All four terms are measured before refitting the model.
if v(2)<ref(2) && v(1)>=ref(1)-.02 && v(3)>=ref(3)-.012 && ...
        v(4)>=ref(4)-.055 && sum(v([1 3 4])-ref([1 3 4]))>2*(v(2)-ref(2))
    cal = trial;
    selected = S;
end
end
