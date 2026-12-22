function aux=pacc_auxfit(Z,Y,binary,o)
% Auxiliary shared nonlinear score. All centers and labels come from
% the current training fold. No pairwise test-to-test distances are used.
[n,d]=size(Z); aux.binary=binary; aux.n=n; aux.features=d;
if binary
    X=spdiags(1./max(1e-12,sqrt(full(sum(Z.^2,2)))),0,size(Z,1),size(Z,1))*Z;
else
    X=max(-5,min(5,full(Z)))/sqrt(max(d,1));
end
% Cache the dense version once for medium-density designs.
if issparse(X) && nnz(X)>.025*numel(X) && numel(X)<1.2e7, X=full(X); end
aux.subsample=n>5400;
if ~aux.subsample
    aux.centers=X;
    A=pacc_gram(aux,X);
    A(1:n+1:end)=A(1:n+1:end)+.18;
    aux.beta=A\Y;
else
    % Nyström features. Directly solve for the landmark coefficients
    % using all the training responses, including non-landmark rows.
    s=min(n,o.landmarks);
    state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
    rng(o.seed,'twister'); ids=randperm(n,s);
    aux.centers=X(ids,:);
    B=pacc_gram(aux,aux.centers);
    H=.18*B+1e-6*eye(s); Q=zeros(s,size(Y,2));
    for start=1:2048:n
        u=start:min(n,start+2047);
        A=pacc_gram(aux,X(u,:));
        H=H+A'*A; Q=Q+A'*Y(u,:);
    end
    aux.beta=H\Q;
end
aux.local=~binary && n>5400;
if aux.local
    aux.train=X; aux.targets=sparse(Y);
    aux.lengths=sum(X.^2,2)';
end
end
