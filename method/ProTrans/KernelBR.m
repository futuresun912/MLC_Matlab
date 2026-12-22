function [H,S,diagnostics]=KernelBR(X,Y,T,maxCenters,lambda)
%KERNELBR Optional nonlinear binary relevance with one shared ridge fit.
%   [H,S,d]=KernelBR(X,Y,T) returns decisions and unbounded L-by-Nt scores.
%   X is N-by-D, Y is binary L-by-N. Only training data enter the basis
%   and threshold calibration. maxCenters (768) limits kernel rank.
%   lambda (.18) is the regularizer of the shared multi-output ridge fit.
validateattributes(X,{'numeric','logical'},{'real','2d','nonempty','finite'});
validateattributes(Y,{'numeric','logical'},{'real','2d','nonempty','binary','ncols',size(X,1)});
validateattributes(T,{'numeric','logical'},{'real','2d','finite','ncols',size(X,2)});
if nargin<4, maxCenters=768; end
if nargin<5, lambda=.18; end
validateattributes(maxCenters,{'numeric'},{'real','scalar','integer','positive','finite'});
validateattributes(lambda,{'numeric'},{'real','scalar','finite','positive'});
lambda=double(lambda);
X=double(X); T=double(T); Y=double(Y);
n=size(X,1); r=min(n,double(maxCenters));
if r<n
    % Restore the calling stream even if the fit is interrupted.
    state=rng; cleanup=onCleanup(@()rng(state)); %#ok<NASGU>
    rng(1,'twister'); rows=randperm(n,r);
else
    rows=1:n;
end
% Check the training representation without additional dense copies.
binary=nnz(X)==nnz(X==1);
if ~binary
    mu=mean(X,1); scale=std(X,0,1);
    keep=scale>0; scale=scale(keep)*sqrt(nnz(keep));
    X=bsxfun(@rdivide,bsxfun(@minus,full(X(:,keep)),mu(keep)),scale);
    T=bsxfun(@rdivide,bsxfun(@minus,full(T(:,keep)),mu(keep)),scale);
end
C=X(rows,:);
% For binary predictors, normalize only the centers and the current block.
% This avoids storing full normalized copies of both X and T.
if binary, C=unit_rows(C); end
G=kernel(C,X(rows,:),binary);
% A small diagonal shift keeps duplicate landmarks numerically safe.
G(1:r+1:end)=G(1:r+1:end)+1e-8;
R=chol((G+G')/2,'lower'); clear G
% Accumulate normal equations in blocks. Never store an N-by-N smoother.
step=max(1,floor(2^20/max(r,size(Y,1))));
A=lambda*eye(r); B=zeros(r,size(Y,1));
% Cache up to 64 MiB of whitened feature blocks for calibration. Retain
% the stable two-stage Cholesky solve even if landmarks nearly coincide.
cache=cell(1,min(ceil(n/step),floor(2^23/(r*step))));
for first=1:step:n
    q=first:min(first+step-1,n);
    F=R\kernel(C,X(q,:),binary);
    A=A+F*F'; B=B+F*Y(:,q)';
    block=(first-1)/step+1;
    if block<=numel(cache), cache{block}=F; end
end
U=chol(A,'lower'); W=U'\(U\B); clear A B
% Fold whitening into the coefficients once, independently of test batches.
testWeights=R'\W;
% Leave-one-response-out scores for this fixed training feature map.
% With h_i the smoother diagonal, prediction without i is
% (fitted_i - h_i y_i)/(1-h_i). No test label or test statistic is used.
grid=.05:.025:.55;
tp=zeros(size(grid)); predicted=tp;
if nargout>2, leverages=zeros(n,1); end
for first=1:step:n
    q=first:min(first+step-1,n);
    block=(first-1)/step+1;
    if block<=numel(cache)
        F=cache{block}; cache{block}=[];
    else
        % For all remaining blocks use raw kernel columns K. For these,
        % U\(R\K) = (R*U)\K. Both factors are lower triangular.
        if block==numel(cache)+1
            U=R*U;
            W=testWeights;
        end
        F=kernel(C,X(q,:),binary);
    end
    h=sum((U\F).^2,1);
    if nargout>2, leverages(q)=h(:); end
    labels=full(Y(:,q));
    z=bsxfun(@rdivide,W'*F-bsxfun(@times,h,labels),max(eps,1-h));
    % histc groups all candidates in one pass. The final bin is +Inf.
    bins=[grid Inf];
    positive=logical(labels);
    if any(positive(:))
        pos=histc(z(positive),bins); %#ok<HISTC>
    else
        pos=zeros(size(bins));
    end
    total=histc(z(:),bins); %#ok<HISTC>
    tp=tp+reshape(pos(1:end-1),1,[]);
    predicted=predicted+reshape(total(1:end-1),1,[]);
end
tp=fliplr(cumsum(fliplr(tp))); predicted=fliplr(cumsum(fliplr(predicted)));
micro=2*tp./max(1,nnz(Y)+predicted);
best=find(micro==max(micro),1,'last');
cut=grid(best);
S=zeros(size(Y,1),size(T,1));
for first=1:step:size(T,1)
    q=first:min(first+step-1,size(T,1));
    S(:,q)=testWeights'*kernel(C,T(q,:),binary);
end
active=any(Y,2);
S(~active,:)=0; S(all(Y,2),:)=1;
H=double(S>=cut);
nonempty=all(any(Y,1));
if nonempty
    q=find(~any(H,1));
    if ~isempty(q)
        % A zero score for an unseen label must not beat negative scores
        % of observed labels when a query lies outside the training range.
        labels=find(active);
        [~,j]=max(S(labels,q),[],1);
        H(sub2ind(size(H),reshape(labels(j),1,[]),reshape(q,1,[])))=1;
    end
end
if nargout>2
    diagnostics=struct('centers',rows,'threshold',cut,'leverage',leverages,...
        'thresholds',grid,'looMicro',micro,'nonempty',nonempty);
end
end

function X=unit_rows(X)
scale=sqrt(full(sum(X.^2,2))); scale(scale==0)=1;
if issparse(X)
    n=size(X,1);X=spdiags(1./scale,0,n,n)*X;
else
    X=bsxfun(@rdivide,X,scale);
end
end

function K=kernel(C,B,binary)
if binary, B=unit_rows(B); end
s=full(C*B');
if binary
    K=1+.8*s+.2*s.^2;
else
    D=max(0,bsxfun(@plus,sum(C.^2,2),sum(B.^2,2)')-2*s);
    % exp(-D) is the fourth power of the broader radial kernel.
    e=exp(-.25*D); clear D
    sq=e.*e;
    K=1+.5*(sq.*sq)+.35*e+.15*s;
end
end
