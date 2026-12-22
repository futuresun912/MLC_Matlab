function [Pre_Labels,Outputs] = rCC(train_data,train_target,test_data,num_block)
%RCC Randomized ridge blocks. Each block observes the preceding block.
%   Use all earlier labels (ordinary CC) when num_block >= label count.
validateattributes(num_block,{'numeric'},{'scalar','real','positive','finite','integer'});
L = size(train_target,1);
if num_block >= L
    [Pre_Labels,Outputs] = CCridge(train_data,train_target,test_data);
    return
end
order = randperm(L);
[B,S] = ccridge_base(train_data,train_target,test_data,0.1);
width = max(1,round(L/double(num_block)));
F = B;
prev = [];
% Traverse labels explicitly, including short tails even when the
% requested block count times the rounded width falls short by > 1.
for first = 1:width:L
    J = order(first:min(first+width-1,L));
    if ~isempty(prev) && ~isempty(F)
        C = S(prev,prev) \ S(prev,J);
        F(:,J) = B(:,J) + (round(F(:,prev))-B(:,prev))*C;
    end
    prev = J;
end
Outputs = F';
Pre_Labels = double(Outputs >= 0.5);
end
