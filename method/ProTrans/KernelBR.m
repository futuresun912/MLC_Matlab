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
if issparse(X), values=nonzeros(X); else, values=X(:); end
binary=all(values==0 | values==1); clear values
if binary
    X=unit_rows(X); T=unit_rows(T);
else
    mu=mean(X,1); scale=std(X,0,1);
    keep=scale>0; scale=scale(keep)*sqrt(nnz(keep));
    X=bsxfun(@rdivide,bsxfun(@minus,full(X(:,keep)),mu(keep)),scale);
    T=bsxfun(@rdivide,bsxfun(@minus,full(T(:,keep)),mu(keep)),scale);
end
C=X(rows,:);
% A small diagonal shift keeps duplicate landmarks numerically safe.
G=kernel(C,C,binary); G(1:r+1:end)=G(1:r+1:end)+1e-8;
R=chol((G+G')/2);
% Accumulate normal equations in blocks. Never store an N-by-N smoother.
step=max(1,floor(2^20/max(r,size(Y,1))));
A=lambda*eye(r); B=zeros(r,size(Y,1));
for first=1:step:n
    q=first:min(first+step-1,n);
    F=kernel(X(q,:),C,binary)/R;
    A=A+F'*F; B=B+F'*Y(:,q)';
end
U=chol(A); W=U\(U'\B);
% Leave-one-response-out scores for this fixed training feature map.
% With h_i the smoother diagonal, prediction without i is
% (fitted_i - h_i y_i)/(1-h_i). No test label or test statistic is used.
grid=.05:.025:.55;
tp=zeros(size(grid)); predicted=tp;
leverages=zeros(n,1);
for first=1:step:n
    q=first:min(first+step-1,n);
    F=kernel(X(q,:),C,binary)/R;
    h=sum((F/U).^2,2); leverages(q)=h;
    z=bsxfun(@rdivide,F*W-bsxfun(@times,h,full(Y(:,q)')),max(eps,1-h));
    % histc groups all candidates in one pass. The final bin is +Inf.
    bins=[grid Inf];
    positive=logical(full(Y(:,q)'));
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
    S(:,q)=(kernel(T(q,:),C,binary)/R*W)';
end
S(~any(Y,2),:)=0; S(all(Y,2),:)=1;
H=double(S>=cut);
nonempty=all(any(Y,1));
if nonempty
    q=find(~any(H,1));
    if ~isempty(q)
        [~,j]=max(S(:,q),[],1);
        H(sub2ind(size(H),j,reshape(q,1,[])))=1;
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

function K=kernel(A,B,binary)
s=full(A*B');
if binary
    K=1+.8*s+.2*s.^2;
else
    D=max(0,bsxfun(@plus,sum(A.^2,2),sum(B.^2,2)')-2*s);
    K=1+.5*exp(-D)+.35*exp(-D/4)+.15*s;
end
end
