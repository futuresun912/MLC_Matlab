function cal = mlsf_rule_v3(m,a,b,Y)
% Balance set accuracy, F scores and errors per positive using one holdout.
best = -Inf;
Y = logical(Y);
pos = sum(Y,2);
for mix=[.35 0 .75 1]
    S = a+mix*(b-a);
    for e=[0 .18 .32]
        for t=[.4 .5 .32 .28 .26 .21 .17 .135 .10 .075 .05]
            c = struct('threshold',t,'exponent',e,'mix',mix, ...
                'validationRows',size(Y,2),'bonus',0,'allowEmpty',false);
            P = mlsf_decide(m,S,c);
            value = quality(P,Y,pos);
            if value>best, best=value; cal=c; end
            if m.nonempty && nnz(P~=Y)>sum(pos)
                c.allowEmpty = true;
                P = mlsf_decide(m,S,c);
                value = quality(P,Y,pos);
                if value>best, best=value; cal=c; end
            end
        end
    end
end
if ~isempty(m.support)
    base = cal;
    S = a+base.mix*(b-a);
    for bonus=[.025 .06 .12 .24]
        c = base;
        c.bonus = bonus;
        P = mlsf_decide(m,S,c);
        value = quality(P,Y,pos);
        if value>best, best=value; cal=c; end
    end
end
end

function value = quality(P,Y,pos)
tp = sum(P & Y,2);
den = pos+sum(P,2);
err = sum(den)-2*sum(tp);
value = mean(all(P==Y,1)) - err/numel(Y) + ...
    mean(2*tp./max(1,den)) + 2*sum(tp)/max(1,sum(den)) - ...
    1.5*max(0,err/max(1,sum(pos))-1.04) - .75*max(0,err/max(1,sum(pos))-.7);
end
