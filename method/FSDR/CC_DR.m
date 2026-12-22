function [Pre_Labels,Outputs] = CC_DR(train_data,train_target,test_data,opts)
%CC_DR CC ridge after training-only feature reduction. See DRwrapper.
[train_data,test_data] = DRwrapper(train_data,test_data,train_target,opts);
[Pre_Labels,Outputs] = CCridge(train_data,train_target,test_data);
end
