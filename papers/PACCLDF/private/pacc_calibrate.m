function cal = pacc_calibrate(channels,Y,m)
% Jointly optimize a single hard prediction for all four criteria.
weights = [.15 .75 .10; .35 .55 .10; .65 .30 .05; .10 .35 .55; 1 0 0];
best = -Inf;
for i=1:size(weights,1)
    for power=[0 .16 .32]
        for t=[.4 .5 .32 .26 .21 .17 .135 .105 .08 .06 .04]
            c = struct('weights',weights(i,:),'threshold',t,'exponent',power, ...
                'validationRows',size(Y,1),'setBonus',0);
            pred = pacc_decode(channels,c,m);
            quality = mean(PACCLDF_metrics(Y,pred));
            if quality > best
                cal = c;
                best = quality;
            end
        end
    end
end
% Second stage prioritizes exact matches among plausible joint sets.
% Retain the original decoder on ties. No held-out combination is added.
base = cal;
best = -Inf;
for bonus = [0 .015 .03 .06 .10]
    for scale = [1 1.25 1.5]
        c = base;
        c.setBonus = bonus;
        c.threshold = scale*base.threshold;
        v = PACCLDF_metrics(Y,pacc_decode(channels,c,m));
        value = 2*v(1) + sum(v(2:4));
        if value>best
            cal = c;
            best = value;
        end
    end
end
end
