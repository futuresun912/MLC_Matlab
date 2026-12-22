function value=MicroFMeasure(test_targets,predict_targets)
%MICROFMEASURE Micro-averaged positive-class F1, zero if undefined.
t=mlc_binary(test_targets); h=mlc_binary(predict_targets,size(t));
value=2*nnz(t&h)/max(1,nnz(t)+nnz(h));
end
