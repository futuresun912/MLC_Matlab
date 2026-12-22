function value=Exact_match(Pre_Labels,test_target)
%EXACT_MATCH Fraction of examples with all labels correct.
t=mlc_binary(test_target); h=mlc_binary(Pre_Labels,size(t));
value=1-nnz(any(xor(t,h),1))/size(t,2);
end
