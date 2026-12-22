function cal = mlsf_tail(m,a,b,Y,base)
% Calibrate the prior exponent within the holdout of the existing fit.
% Limit deterioration in both set accuracy and errors per positive.
Y = logical(Y);
npos = sum(Y,2);
S = a+base.mix*(b-a);
ref = metrics(mlsf_decide(m,S,base),Y,npos);
cal = base;
best = utility(ref);
for e=[.32 .45 .60 .75]
    for scale=[1 .9 .8 1.1]
        c = base;
        c.exponent = e;
        c.threshold = scale*base.threshold;
        v = metrics(mlsf_decide(m,S,c),Y,npos);
        if v(1)<ref(1)-min(.012,.20*ref(1)) || v(2)>ref(2)+.04 || ...
                v(3)<=ref(3) || v(4)<ref(4)-.012
            continue
        end
        if utility(v)>best
            best = utility(v);
            cal = c;
        end
    end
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
