function values = PACCLDF_metrics(truth,pred)
%PACCLDF_METRICS Exact match, example Jaccard, macro F1, micro F1.
% Both inputs are binary N-by-L matrices. An empty set matches itself.
% A label with no actual or predicted positives contributes zero to macro F1.
if ~isequal(size(truth),size(pred)) || isempty(truth) || ~ismatrix(truth) || ...
        ~all(truth(:)==0 | truth(:)==1) || ~all(pred(:)==0 | pred(:)==1)
    error('PACCLDF:Metrics','Expected equally sized nonempty binary matrices.');
end
tp = truth & pred;
un = sum(truth | pred,2);
den = sum(double(truth),1)+sum(double(pred),1);
values = full([mean(all(truth==pred,2)), mean((sum(tp,2)+(un==0))./max(1,un)), ...
    mean(2*sum(tp,1)./max(1,den)), 2*nnz(tp)/max(1,sum(den))]);
end
