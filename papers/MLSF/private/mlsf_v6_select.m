function [cal,selected] = mlsf_v6_select(m,X,Y,V,T,a,b,base,n)
% Compare fixed anchors with the adaptive V5 rule on the same holdout.
% Bound any increase in validation errors per positive. This guards
% against a tail correction that floods a sparse panel with false alarms.
cal = base;
selected = [];
if (isfield(base,'cubic') && base.cubic) || nnz(X)~=nnz(X==1)
    return
end
card = sum(m.prior);
compact = n<=2048 && size(X,2)>=n && nnz(X)<=.04*numel(X) && ...
    m.nonempty && card<=1.6;
wide = m.options.v6Tail && numel(m.prior)>=64 && size(T,2)>=100 && card>=2;
if ~compact && ~wide, return; end
T = logical(T);
pos = sum(T,2);
S = a+base.mix*(b-a);
ref = scores(mlsf_decide(m,S,base),T,pos);
trial=base;
trial.bonus=0;
trial.mix=.35;
S=a+trial.mix*(b-a);
if compact
    % A count-space ridge fit is useful when each training example
    % has only a few binary indicators. Keep the all-hinge path separate.
    trial.threshold=.5;
    trial.exponent=.20;
    trial.allowEmpty=false;
    trial.directV6=true;
    m=mlsf_direct_v6(m,X,Y);
    S=mlsf_blend_v6(m,V,S);
    val=scores(mlsf_decide(m,S,trial),T,pos);
    if isfield(m,'options') && isfield(m.options,'v13') && m.options.v13
        % Try a modest recall increase only where the same held-out
        % rows support it after the nonempty decoder.
        lower=trial;
        lower.threshold=.45;
        alt=scores(mlsf_decide(m,S,lower),T,pos);
        if alt(2)<=val(2)+.01 && alt(1)>=val(1)-.015 && ...
                alt(3)>=val(3)-.005 && alt(4)>val(4)
            trial=lower;
            val=alt;
        end
    end
    if val(1)>=ref(1)-.035 && val(2)<=ref(2)+.05 && ...
            val(3)>=ref(3)-.015 && val(4)>=ref(4)-.025
        cal=trial;
        if nargout>1 && m.options.rankCalibration, selected = S; end
    end
elseif ref(4)<.25
    % Shrink noisy grid estimates toward a smooth prevalence curve.
    % Below mean prevalence the slope is steeper. A single near miss
    % on an otherwise empty output can be promoted.
    trial.threshold=.24;
    trial.exponent=.35;
    trial.tailExponent=.45;
    trial.singleRatio=.925;
    trial.allowEmpty=true;
    val=scores(mlsf_decide(m,S,trial),T,pos);
    if val(1)>=ref(1)-.006 && val(2)<=max(1.055,ref(2)+.025) && ...
            val(3)>=ref(3)-.006 && val(4)>=ref(4)-.04
        cal=trial;
    end
end
end

function v=scores(P,Y,pos)
tp = 2*sum(P & Y,2);
den = pos+sum(P,2);
v = [mean(all(P==Y,1)),sum(den-tp)/max(1,sum(pos)), ...
     mean(tp./max(1,den)),sum(tp)/max(1,sum(den))];
end
