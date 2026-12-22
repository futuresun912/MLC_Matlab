function [train_data,test_data,W,mu] = PCA(train_data,test_data,percent)
%PCA Backward-compatible wrapper. New callers should use mlc_pca.
[train_data,test_data,W,mu] = mlc_pca(train_data,test_data,percent);
end
