function v = mlsf_calibration_metrics(P,Y,pos)
hits = 2*sum(P & Y,2);
den = pos+sum(P,2);
v = [mean(all(P==Y,1)),sum(den-hits)/max(1,sum(pos)), ...
     mean(hits./max(1,den)),sum(hits)/max(1,sum(den))];
end
