function [K,model]=kernelbr_block(model,B,allLandmarks)
%KERNELBR_BLOCK Kernel between the fitted landmarks and one block of rows.
%   The first call uses the landmarks themselves to initialize the map.
init=nargin==3;
if model.binary
    % Keep the original pair of independent normalizations so the
    % landmark Gram follows the same BLAS path as the one-shot model.
    if init, model.centers=unit_rows(B); end
    B=unit_rows(B);
    s=full(model.centers*B');
    K=1+.8*s+.2*s.^2;
    return
end
if init
    model.tiled=numel(model.columns)*size(B,1)>2^22;
    if model.tiled
        % Wide continuous designs retain uncentered landmarks in their
        % original representation. Never expand a wide sparse map at once.
        model.centers=B(:,model.columns);
    else
        model.centers=transform(B(:,model.columns),model.mu,model.scale);
        model.squared=sum(model.centers.^2,2);
    end
end
if ~model.tiled
    if init && allLandmarks
        Z=model.centers;
    else
        Z=transform(B(:,model.columns),model.mu,model.scale);
    end
    s=model.centers*Z';
    r=model.squared; t=sum(Z.^2,2);
else
    nr=size(model.centers,1); nt=size(B,1);
    s=zeros(nr,nt); r=zeros(nr,1); t=zeros(nt,1);
    width=max(1,floor(2^22/max(nr,model.step)));
    for first=1:width:numel(model.columns)
        ix=first:min(first+width-1,numel(model.columns));
        A=transform(model.centers(:,ix),model.mu(ix),model.scale(ix));
        Z=transform(B(:,model.columns(ix)),model.mu(ix),model.scale(ix));
        s=s+A*Z'; r=r+sum(A.^2,2); t=t+sum(Z.^2,2);
    end
end
D=max(0,bsxfun(@plus,r,t')-2*s);
e=exp(-.25*D); clear D
sq=e.*e;
K=1+.5*(sq.*sq)+.35*e+.15*s;
end

function Z=transform(B,mu,scale)
Z=bsxfun(@rdivide,bsxfun(@minus,full(B),mu),scale);
end

function X=unit_rows(X)
scale=sqrt(full(sum(X.^2,2))); scale(scale==0)=1;
if issparse(X)
    n=size(X,1);X=spdiags(1./scale,0,n,n)*X;
else
    X=bsxfun(@rdivide,X,scale);
end
end
