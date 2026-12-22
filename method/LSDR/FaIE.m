function [Yt_pred,Outputs] = FaIE(train_data,train_target,test_data,M)
%FAIE Feature-aware implicit label space encoding with CCridge.
%   M in (0,1] is the fraction of labels to retain. Both outputs are L-by-Nt.
[Yt_pred,Outputs] = mlc_label_predict(train_data,train_target,test_data,M,'faie');
end
