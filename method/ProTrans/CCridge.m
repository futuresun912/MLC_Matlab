function [Pre_Labels,Outputs] = CCridge(train_data,train_target,test_data,order,lambda)
%CCRIDGE Ridge classifier chain with a shared feature factorization.
%   [H,F] = CCridge(X,Y,Xt) accepts N-by-D, L-by-N and Nt-by-D.
%   H and raw F are L-by-Nt. A random chain is drawn as in the original.
%   Pass an explicit permutation as argument 4 for a deterministic chain.
%   Argument 5 is a positive ridge penalty (default 0.1, including bias).
%   Continuous targets are accepted for label-space encoders.
L = size(train_target,1);
if nargin < 5, lambda = 0.1; end
if nargin < 4 || isempty(order)
    order = randperm(L);
else
    validateattributes(order,{'numeric'},{'real','vector','integer','numel',L});
    order = double(order(:)');
    if ~isequal(sort(order),1:L)
        error('MLC:Order','Chain order must be a permutation of 1:L.');
    end
end
[B,S] = ccridge_base(train_data,train_target,test_data,lambda);
[Pre_Labels,Outputs] = ccridge_decode(B,S,order);
end
