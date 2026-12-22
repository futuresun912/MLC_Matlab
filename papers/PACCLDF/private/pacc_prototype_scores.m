function [P,S] = pacc_prototype_scores(b,X,robust)
% Each column of S is local evidence. Competition between these scores
% happens only after forming all local terms. This expert is optional.
S=-100*ones(size(X,1),numel(b));
for j=1:numel(b)
    a=b{j};
    if isempty(a), continue;end
    Z=full(X(:,a.f));
    D=(Z-a.center)/a.scale;
    R=(Z-a.base)./a.std;
    if nargin>=3 && robust
        % Distance relative to the estimated half-width. Soften the
        % out-of-region penalty when few training examples define it.
        h = abs(D)/sqrt(3);
        S(:,j) = mean(log(a.std/a.scale)+.35*R.^2-.05*h.^2 ...
            -sqrt(min(80,a.mass))*max(0,h-.95)-.5*(h>1),2);
        continue
    end
    boundary = max(abs(D)-sqrt(3),0);
    S(:,j)=mean(log(a.std/a.scale)+.2*R.^2-.15*D.^2-min(25,a.mass)*boundary,2);
end
P=exp(13*(S-max(S,[],2)));
P=P./sum(P,2);
end
