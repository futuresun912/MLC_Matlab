function [Pre_Labels,Outputs] = BRridge(train_data,train_target,test_data,lambda)
%BRRIDGE Fit all independent targets with one ridge factorization.
%   Inputs are N-by-D, L-by-N and Nt-by-D. Lambda defaults to 0.1.
%   Binary labels and unthresholded scores are L-by-Nt.
if nargin < 4, lambda = 0.1; end
Outputs = ccridge_base(train_data,train_target,test_data,lambda)';
Pre_Labels = double(Outputs >= 0.5);
end
