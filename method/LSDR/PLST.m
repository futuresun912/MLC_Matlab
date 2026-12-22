function [Yt_pred,Outputs] = PLST(train_data,train_target,test_data,M)
%PLST Principal label space transformation with ridge regression.
%   M in (0,1] is the fraction of labels to retain. Both outputs are L-by-Nt.
[Yt_pred,Outputs] = mlc_label_predict(train_data,train_target,test_data,M,'plst');
end
