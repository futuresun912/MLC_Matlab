function cal = cl_guard_v2(model,X,Y,base)
% Secondary selection on the existing inner holdout. No new model fits.
% Change the original rule only for a strict exact-match improvement.
[A,route,H] = cl_channels(model,X,[1 0 0]);
W = [1 0 0; .5 .5 0; .25 .75 0; .5 0 .5; .25 0 .75; .2 .4 .4];
Y = logical(Y);
positives = sum(Y,2);
w = base.weights;
S = A*w(1)+H{1}*w(2)+H{2}*w(3);
top = [];
if model.nonempty, top = cl_top(model,S,route); end
ref = evaluate(S,base.threshold,top,Y,positives);
best = ref;
cal = base;
for j=1:size(W,1)
    w = W(j,:);
    S = A*w(1)+H{1}*w(2)+H{2}*w(3);
    if model.nonempty, top = cl_top(model,S,route); end
    for t=[.15 .2 .25 .30 .33 .35 .375 .40 .425 .45 .475 .5 .525 .55 .60 .65]
        v = evaluate(S,t,top,Y,positives);
        if v(1)<=ref(1) || v(2)<ref(2)-.001 || ...
                v(3)<ref(3)-.005 || v(4)<ref(4)-.005
            continue
        end
        if v(1)>best(1) || (v(1)==best(1) && sum(v(2:4))>sum(best(2:4)))
            cal.weights = w;
            cal.threshold = t;
            best = v;
        end
    end
end
cal.guardReference = ref;
cal.guardSelected = best;
cal.guardChanged = best(1)>ref(1);
end

function v = evaluate(S,t,top,Y,npos)
% Match the deployed CLMLC_predict threshold arithmetic.
P = S+(.5-t)>=.5;
if ~isempty(top)
    cols = find(~any(P,1));
    rows = top(cols);
    if ~isempty(cols)
        P(sub2ind(size(P),rows(:),cols(:))) = true;
    end
end
tp = 2*sum(P & Y,2);
den = sum(P,2)+npos;
miss = P~=Y;
v = [1-nnz(any(miss,1))/size(P,2),1-nnz(miss)/numel(Y), ...
    mean(tp./max(1,den)),sum(tp)/max(1,sum(den))];
end
