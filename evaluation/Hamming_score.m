function value=Hamming_score(Pre_Labels,test_target)
%HAMMING_SCORE Fraction of correct label decisions, i.e. one minus loss.
t=mlc_binary(test_target); h=mlc_binary(Pre_Labels,size(t));
value=1-nnz(xor(t,h))/numel(t);
end
