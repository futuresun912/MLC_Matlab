function out = occ_text_v13(model,X,Y,prior,ensemble)
%OCC_TEXT_V13 Weight masked binary inputs or calibrate rare-label scores.
% A three-argument call updates one chain from its own training sample.
% Five arguments select a pooled rule from holdout or out-of-bag scores.
if nargin==3
    % Attenuate frequent indicators without expanding any node mask.
    % The fourth root and clipping limit leverage from rare words.
    % Correct each intercept to preserve the training mean direct score.
    n=size(X,1);
    counts=full(sum(X,1));
    freq=(counts+.5)/(n+1);
    gain=min(2,max(.5,(.1./freq).^.25));
    delta=model.W.*(gain'-1);
    out=model;
    out.W=model.W+delta;
    out.bias=model.bias-(counts*delta/n)';
    return
end
out=model;
[L,n]=size(Y);
if n<100 || nnz(Y)<32 || ~any(prior>0 & prior<1), return; end
% OOB averages use fewer members than the deployed ensemble. Shrink
% deviations on the validation panel before choosing the cutoff curve.
S=X;
if ensemble, S=prior+.80*(S-prior); end
positive=sum(Y,2);
shift=zeros(L,1);
if isfield(model,'cutoffShift'), shift=model.cutoffShift; end
c=occ_rule(model,prior,false,0);
baseline=quality(S,Y,positive,prior,max(-.5*c.offset,-c.offset+shift));
% A few held-out examples cannot identify a separate threshold per label.
% Pool cutoffs across labels, retaining a small bounded bias correction.
shift=max(-.04,min(.04,.1*shift));
shift(prior<=0 | prior>=1)=0;
ratio=max(.04,min(4,prior/max(eps,mean(prior))));
weights=[.8; -.08; 1.8; 1];
reference=baseline*weights;
best=reference;
for exponent=[.35 .45 .55]
    curve=ratio.^exponent;
    for t=[.26 .24 .22 .20 .18 .16 .14 .12 .10]
        q=quality(S,Y,positive,prior,max(.5*t*curve,t*curve+shift));
        % Bound exact-set losses and bit errors per positive on the
        % calibration panel. Keep the old rule if no candidate qualifies.
        if q(1)<baseline(1)-.035 || q(2)>max(1.45,baseline(2)), continue; end
        utility=q*weights;
        if utility>best
            best=utility;
            out.threshold=t;
            out.exponent=exponent;
        end
    end
end
if best>reference
    out.cutoffShift=shift;
    out.bonus=0;
    if isfield(out,'guardSelected'), out.guardSelected=false; end
    if isfield(out,'guardDelta'), out.guardDelta=zeros(1,4); end
    if isfield(out,'balanceAdjustment'), out=rmfield(out,'balanceAdjustment'); end
    out.textCalibration=true;
    out.textObjective=best;
    out.textGain=best-reference;
end
end

function q=quality(S,Y,positive,prior,cut)
P=S>=cut;
P(prior<=0,:)=false;
P(prior>=1,:)=true;
tp=sum(P & Y,2);
den=sum(P,2)+positive;
err=P~=Y;
q=[mean(~any(err,1)), nnz(err)/sum(positive), ...
    mean(2*tp./max(1,den)), 2*sum(tp)/max(1,sum(den))];
end
