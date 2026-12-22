function [mix,cut]=pacc_policy(aux,prior)
% Fixed per-family defaults. Cutoffs act on local probabilities before MAP.
r=max(.04,min(4,prior/max(eps,mean(prior))));
if aux.binary
    mix=.25;
    if numel(prior)>256, t=.17*r.^.33;
    elseif sum(prior)<1.6 && numel(prior)>50, mix=.15; t=.22*r.^.2;
    elseif sum(prior)<1.6, t=.29*r.^.15;
    else, t=.26*r.^.28;
    end
elseif aux.local
    mix=.25; t=.30*r.^.25;
elseif sum(prior)<=1.5 && numel(prior)>=10
    mix=.25; t=.31*r.^.18;
else
    mix=.22; t=.425*r.^.1;
end
t=max(.02,min(.85,t)); cut=log(t./(1-t));
end
