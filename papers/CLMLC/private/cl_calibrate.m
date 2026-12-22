function cal = cl_calibrate(model,X,Y)
%CL_CALIBRATE One setting per training fold for all metrics and labels.
[chain,route,aux] = cl_channels(model,X,[1 0 0]);
weights = [1 0 0; .5 .5 0; .25 .75 0; .5 0 .5; .25 0 .75; .2 .4 .4];
best = -Inf;
for i=1:size(weights,1)
    w = weights(i,:);
    s = w(1)*chain+w(2)*aux{1}+w(3)*aux{2};
    if model.nonempty, top = cl_top(model,s,route); end
    for threshold=[.5 .4 .33 .25 .2 .15]
        p = s>=threshold;
        if model.nonempty
            cols = find(~any(p,1));
            p(top(cols)+(cols-1)*size(p,1)) = true;
        end
        tp = sum(p.*Y,2);
        den = sum(p+Y,2);
        exact = mean(all(p==Y,1));
        ham = mean(p(:)==Y(:));
        macro = mean(2*tp./max(1,den));
        micro = 2*sum(tp)/max(1,sum(den));
        quality = 2*exact+ham+macro+2*micro;
        if quality>best
            best = quality;
            cal = struct('weights',w,'threshold',threshold,'validationRows',size(X,1));
        end
    end
end
end
