function [Pre_Labels,Outputs] = EMLC(train_data,train_target,test_data,m,model)
%EMLC Average hard votes from m randomized models (ties predict positive).
%   All orders of a ridge chain share the same feature fit and Schur
%   complement. User-supplied learners are called once per member.
validateattributes(m,{'numeric'},{'real','scalar','integer','positive','finite'});
m = double(m);
L = size(train_target,1);
Outputs = zeros(L,size(test_data,1));
chains = isequal(model,@CCridge);
if chains
    [B,S] = ccridge_base(train_data,train_target,test_data,0.1);
end
for i = 1:m
    if chains
        H = ccridge_decode(B,S,randperm(L));
    elseif isequal(model,@rCC)
        H = model(train_data,train_target,test_data,10);
    else
        H = model(train_data,train_target,test_data);
    end
    Outputs = Outputs + double(H);
end
Outputs = Outputs/m;
Pre_Labels = round(Outputs);
end
