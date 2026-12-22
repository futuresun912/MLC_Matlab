function [train_data,test_data,W,mu] = DRwrapper(X,T,Y,alg)
%DRWRAPPER Learn a feature projection on the training rows only.
%   [A,B,W,mu] = DRwrapper(X,T,Y,alg), with L-by-N labels Y, returns
%   A = (X-mu)*W and B = (T-mu)*W. Algorithms are OPLS, HSL, CCA or PCA.
%   OPLS, clique HSL and CCA use ridge 1 and at most 50 directions.
%   As in the original wrapper they fit on centered training features
%   and apply W to raw features. PCA subtracts the training mean.
if strcmpi(alg,'PCA')
    [train_data,test_data,W,mu] = mlc_pca(X,T,0.3);
    return
end
validateattributes(X,{'numeric','logical'},{'real','2d','finite','nonempty'});
validateattributes(T,{'numeric','logical'},{'real','2d','finite','ncols',size(X,2)});
validateattributes(Y,{'numeric','logical'},{'real','2d','finite','nonempty','ncols',size(X,1)});
if ~any(strcmpi(alg,{'opls','hsl','cca'}))
    error('MLC:Reduction','Expected OPLS, HSL, CCA or PCA.');
end
opts = struct('alg','2s','type',lower(char(alg)),'reg_2norm',1, ...
              'Lap_type','clique','centerX',true);
X = double(X);
vary = full(max(X,[],1) ~= min(X,[],1));
if all(vary)
    W = TwoStage_DR(X',double(Y),opts);
elseif any(vary)
    active = TwoStage_DR(X(:,vary)',double(Y),opts);
    W = zeros(size(X,2),size(active,2));
    W(vary,:) = active;
else
    W = zeros(size(X,2),1);
end
mu = zeros(1,size(X,2));
train_data = X*W;
test_data = double(T)*W;
end
