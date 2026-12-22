function [cal,selected] = mlsf_v4_select(m,X,Y,Xv,Yv,S,base,n)
% Compare a fixed, prevalence-scaled alternative on the existing holdout.
% n only bounds the memory required at the subsequent full-data refit.
cal = base;
selected = [];
Yv = logical(Yv);
npos = sum(Yv,2);
ref = metrics(mlsf_decide(m,S,base),Yv,npos);
trial = base;
trial.cubic = n<=2048;
if trial.cubic
    m = mlsf_cubic_fit(m,X,Y);
    S = mlsf_cubic_mix(m,Xv,S);
    trial.allowEmpty = false;
    trial.threshold = .4;
    trial.bonus = .025*double(~isempty(m.support));
else
    % For low recall, reduce dependence on frequent sets. High recall
    % tasks keep the regular V3 tail search and its selected decision.
    if ref(4)>=.25, return; end
    trial.threshold = .25;
    trial.allowEmpty = true;
    trial.bonus = 0;
end
trial.exponent = .35;
v = metrics(mlsf_decide(m,S,trial),Yv,npos);
if v(3)>ref(3) && v(2)<=ref(2)+.10 && ...
        v(1)>=ref(1)-.02 && v(4)>=ref(4)-.04 && utility(v)>utility(ref)
    cal = trial;
    if nargout>1 && trial.cubic && m.options.rankCalibration, selected = S; end
end
end

function v = metrics(P,Y,npos)
hits = 2*sum(P & Y,2);
den = npos+sum(P,2);
v = [mean(all(P==Y,1)),sum(den-hits)/max(1,sum(npos)), ...
     mean(hits./max(1,den)),sum(hits)/max(1,sum(den))];
end

function q = utility(v)
q = v(1)-.1*v(2)+2*v(3)+.5*v(4);
end
