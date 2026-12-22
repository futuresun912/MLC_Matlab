function [H,S,info]=ShrinkCLMLC(X,Y,T,K)
%SHRINKCLMLC Local ridge predictions shrunk toward a global ridge model.
%   [H,S,info]=ShrinkCLMLC(X,Y,T,K) uses N-by-D inputs and L-by-N labels.
%   H and S are L-by-Ntest decisions and regression scores. Both fits use
%   the CLMLC OPLS + PCA representation. Small clusters borrow more from
%   the global fit. The original CLMLC and metaCC remain separate methods.
%   Seed the caller's RNG for repeatable splits and k-means initializations.
if nargin<4, K=5; end
validateattributes(X,{'numeric','logical'},{'real','2d','nonempty','finite'});
validateattributes(Y,{'numeric','logical'},{'real','2d','nonempty','binary','ncols',size(X,1)});
validateattributes(T,{'numeric','logical'},{'real','2d','finite','ncols',size(X,2)});
validateattributes(K,{'numeric'},{'real','finite','scalar','positive','integer'});
X=double(X); Y=double(Y); T=double(T); K=double(K);
n=size(X,1); cut=.5;
grid=.5:-.025:.05;
quality=NaN(size(grid)); val=[];
if n>=20
    % Refit the entire supervised projection inside the training split.
    % Choose the largest tied threshold. No outer test examples participate.
    val=randperm(n,min(2048,ceil(n/5)));
    tr=true(1,n); tr(val)=false;
    pred=fit_predict(X(tr,:),Y(:,tr),X(val,:),K);
    Z=Y(:,val); winners=forced_winners(pred,Y(:,tr));
    for j=1:numel(grid)
        P=pred>=grid(j); P(winners)=true;
        micro=2*nnz(P & Z)/max(1,nnz(Z)+nnz(P));
        quality(j)=(micro+mean(all(P==Z,1)))/2;
    end
    [~,j]=max(quality); cut=grid(j);
end
S=fit_predict(X,Y,T,K);
H=double(S>=cut); H(forced_winners(S,Y))=1;
info=struct('threshold',cut,'validationRows',val,'thresholds',grid,...
            'validationScore',quality);
end

function S=fit_predict(X,Y,T,K)
% Binary features use cosine geometry. Scale real columns by training
% dispersion. The OPLS step centers the design without densifying it.
if issparse(X), val=nonzeros(X); else, val=X(:); end
if all(val==0 | val==1)
    X=row_normalize(X); T=row_normalize(T);
else
    sd=full(std(X,0,1));
    keep=sd>0 & full(max(X,[],1)~=min(X,[],1));
    weights=zeros(size(sd));
    weights(keep)=1./(sd(keep)*sqrt(nnz(keep)));
    X=scale_columns(X,weights); T=scale_columns(T,weights);
end
[X,T]=DRwrapper(X,T,Y,'OPLS');
[X,T]=mlc_pca(X,T,.8);
S=regress_block(X,Y,T);
K=min(K,size(X,1));
if K>1 && ~isempty(T) && any(X(:))
    [labels,C]=litekmeans(X,K,'MaxIter',50);
    [~,nearest]=min(bsxfun(@minus,sum(C.^2,2)',2*T*C'),[],2);
    for j=1:K
        tr=labels==j; q=nearest==j;
        if ~any(q) || ~any(tr), continue; end
        % Two global pseudo-observations per coefficient (including bias).
        w=nnz(tr)/(nnz(tr)+2*(size(X,2)+1));
        S(:,q)=w*regress_block(X(tr,:),Y(:,tr),T(q,:))+(1-w)*S(:,q);
    end
end
S(~any(Y,2),:)=0; S(all(Y,2),:)=1;
end

function winners=forced_winners(S,Y)
% If training has no empty sets, force each query's highest active score.
% This changes only empty decisions at positive thresholds. Cache once per
% fit rather than scanning the entire training matrix at every cutoff.
winners=[];
if ~isempty(S) && all(any(Y,1))
    active=find(any(Y,2));
    [~,i]=max(S(active,:),[],1);
    winners=sub2ind(size(S),reshape(active(i),1,[]),1:size(S,2));
end
end

function X=row_normalize(X)
s=sqrt(full(sum(X.^2,2)));
s(s==0)=1;
if issparse(X)
    n=size(X,1); X=spdiags(1./s,0,n,n)*X;
else
    X=bsxfun(@rdivide,X,s);
end
end

function X=scale_columns(X,s)
if issparse(X)
    n=size(X,2); X=X*spdiags(s',0,n,n);
else
    X=bsxfun(@times,X,s);
end
end

function S=regress_block(X,Y,T)
% Centering permits an unpenalized intercept. The same ridge solve fits
% all label columns, including labels that are absent from this cluster.
mu=mean(X,1); X=bsxfun(@minus,X,mu); T=bsxfun(@minus,T,mu);
W=ridgereg_solve(X,Y',.1);
S=bsxfun(@plus,(T*W)',full(mean(Y,2)));
end
