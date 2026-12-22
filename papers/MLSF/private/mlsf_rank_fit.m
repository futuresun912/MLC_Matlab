function map = mlsf_rank_fit(S,Y,prior,nTrain)
%MLSF_RANK_FIT Monotone logistic maps for comparing labels within a row.
% S contains only out-of-sample inner scores. Centering by label removes
% location differences between chains. Jeffreys smoothing keeps the
% prior log odds finite even for labels absent in the inner fit.
center = mean(S,2);
Z = S-center;
p = (nTrain*prior+.5)/(nTrain+1);
offset = log(p./(1-p));
% Estimate a shared nonnegative slope. A unit change on the probability
% scale corresponds to a logit slope of four at p=.5. Use that scale
% for a weak quadratic penalty, also bounding separated solutions.
penalty = 1/16;
bound = max(abs(Z),[],2);
shared = 4;
for iter = 1:32
    P = 1./(1+exp(-(offset+shared*Z)));
    grad = sum(sum((Y-P).*Z))+penalty*(4-shared);
    curv = sum(sum(P.*(1-P).*Z.^2))+penalty;
    step = max(-shared,grad/curv);
    if abs(step)<1e-7, break; end
    shared = shared+step/max(1,abs(step)*max(bound));
end
% Shrink each intercept toward its prior log odds and each slope toward
% the pooled fit. Bound Newton steps to one logit unit at any observed
% point, with a one-variable update at the nonnegative slope boundary.
a = offset;
b = shared*ones(size(a));
for iter = 1:32
    P = 1./(1+exp(-(a+b.*Z)));
    W = P.*(1-P);
    g = sum(Y-P,2)+offset-a;
    h = sum((Y-P).*Z,2)+penalty*(shared-b);
    u = sum(W,2)+1;
    v = sum(W.*Z,2);
    w = sum(W.*Z.^2,2)+penalty;
    db = max(-b,(h-v.*g./u)./(w-v.^2./u));
    da = (g-v.*db)./u;
    change = abs(da)+bound.*abs(db);
    if max(change)<1e-7, break; end
    divisor = max(1,change);
    a = a+da./divisor;
    b = max(0,b+db./divisor);
end
map = struct('center',center,'intercept',a,'slope',b, ...
    'sharedSlope',shared,'validationRows',size(S,2));
end
