function [Pre_Labels,Outputs] = CLMLC(train_data,train_target,test_data,num_cluster,model)
%CLMLC Project with regularized OPLS, retain 80% of the projected
% directions by PCA, then learn cluster-specific models.
if nargin<5, model=@metaCC; end
[X,T]=DRwrapper(train_data,test_data,train_target,'OPLS');
[X,T]=mlc_pca(X,T,.8);
[Pre_Labels,Outputs]=CBMLC(X,train_target,T,num_cluster,model);
end
