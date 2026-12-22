function [Pre_Labels,Outputs] = BR_DR(train_data,train_target,test_data,opts)
%BR_DR BR ridge after training-only feature reduction. See DRwrapper.
[train_data,test_data] = DRwrapper(train_data,test_data,train_target,opts);
[Pre_Labels,Outputs] = BRridge(train_data,train_target,test_data);
end
