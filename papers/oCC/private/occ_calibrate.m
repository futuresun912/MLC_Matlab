function rule = occ_calibrate(X,Y,opts)
%OCC_CALIBRATE Choose a single post-chain decision rule on training rows.
% Refit the order, feature masks, parent sets, and all weights independently.
n = size(X,1);
ids = randperm(n);
count = round(.2*n);
val = ids(1:count);
fit = ids(count+1:end);
opts.calibrate = false;
inner = oCC_train(X(fit,:),Y(fit,:)',opts);
[~,s] = oCC_predict(inner,X(val,:));
truth = logical(Y(val,:)');
prior = mean(Y(fit,:),1)';
force = all(any(Y(fit,:),2));
best = -Inf;
for e=[0 .2 .4]
    for t=unique([opts.ridgeThreshold .5 .4 .33 .25 .2 .15 .1 .075 .05],'stable')
        rule0 = struct('threshold',t,'exponent',e,'validationRows',count);
        m = occ_rule(rule0,prior,force,opts.ridgeThreshold);
        p = occ_decode(s,m)>=0;
        tp = sum(p & truth,2);
        den = sum(p,2)+sum(truth,2);
        quality = mean(all(p==truth,1))+mean(p(:)==truth(:)) ...
            +mean(2*tp./max(1,den))+2*sum(tp)/max(1,sum(den));
        if quality>best
            best = quality;
            rule = rule0;
        end
    end
end
end
