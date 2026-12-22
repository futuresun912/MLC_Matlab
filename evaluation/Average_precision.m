function value=Average_precision(Outputs,test_target)
%AVERAGE_PRECISION Mean precision at positive ranks, for mixed-label examples.
value=mlc_rank(Outputs,test_target);
end
