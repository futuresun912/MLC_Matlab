function a=pacc_design(X,Y,lambda)
% Prepare one centered design and reuse it across conditional MI blocks.
% Sparse designs retain their sparsity whenever implicit centering is used.
[n,d]=size(X);
if issparse(X) && nnz(X)>.025*numel(X) && numel(X)<1.2e7
    X=full(X);
end
m=full(mean(X,1)); mu=m;
if ~issparse(X), X=X-m; mu(:)=0; end
varX=max(0,full(sum(X.^2,1))/n-mu.^2)';
U=[];
if ~issparse(X) && d>1 && d<=1250
    p=max(.5/(n+1),min(1-.5/(n+1),mean(Y,1)));
    shift=max(lambda/median(n*p.*(1-p)),.001);
    C=X'*X/n;
    C(1:d+1:end)=C(1:d+1:end)+shift;
    U=chol(C);
end
a=struct('X',X,'mean',m,'offset',mu,'variance',varX,'factor',U);
end
