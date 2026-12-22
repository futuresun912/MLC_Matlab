function [H,S,info]=ShrinkCLMLC(X,Y,T,K,mode)
%SHRINKCLMLC Local ridge predictions shrunk toward a global ridge model.
%   [H,S,info]=ShrinkCLMLC(X,Y,T,K) uses N-by-D inputs and L-by-N labels.
%   H and S are L-by-Ntest decisions and regression scores. Both fits use
%   the CLMLC OPLS + PCA representation. Small clusters borrow more from
%   the global fit. The original CLMLC and metaCC remain separate methods.
%   Seed the caller's RNG for repeatable splits and k-means initializations.
%   'sets' as argument five adds bounded nonlinear coordinates on
%   continuous data and models recurring label sets jointly. H may be
%   corrected by a complete set while S retains the label-wise scores.
if nargin<4, K=5; end
if nargin<5, mode='ridge'; end
useSets=strcmp(validatestring(mode,{'ridge','sets'}),'sets');
validateattributes(X,{'numeric','logical'},{'real','2d','nonempty','finite'});
validateattributes(Y,{'numeric','logical'},{'real','2d','nonempty','binary','ncols',size(X,1)});
validateattributes(T,{'numeric','logical'},{'real','2d','finite','ncols',size(X,2)});
validateattributes(K,{'numeric'},{'real','finite','scalar','positive','integer'});
X=double(X); Y=double(Y); T=double(T); K=double(K);
n=size(X,1); cut=.5;
grid=.5:-.025:.05;
quality=NaN(size(grid)); val=[]; gate=Inf;
if n>=20
    % Refit the entire supervised projection inside the training split.
    % Choose the largest tied threshold. No outer test examples participate.
    val=randperm(n,min(2048,ceil(n/5)));
    tr=true(1,n); tr(val)=false;
    [pred,sets,rates]=fit_predict(X(tr,:),Y(:,tr),X(val,:),K,useSets);
    Z=Y(:,val); winners=forced_winners(pred,Y(:,tr));
    for j=1:numel(grid)
        P=pred>=grid(j); P(winners)=true;
        micro=2*nnz(P & Z)/max(1,nnz(Z)+nnz(P));
        quality(j)=(micro+mean(all(P==Z,1)))/2;
    end
    [~,j]=max(quality); cut=grid(j);
    if ~isempty(sets)
        base=pred>=cut; base(winners)=true;
        gate=choose_gate(base,Z,sets,rates);
    end
end
[S,sets,rates]=fit_predict(X,Y,T,K,useSets);
H=double(S>=cut); H(forced_winners(S,Y))=1;
if isfinite(gate) && ~isempty(sets) && ~isempty(T)
    [v,j]=max(rates,[],1);
    use=v>=gate;
    H(:,use)=sets(:,j(use));
end
info=struct('threshold',cut,'validationRows',val,'thresholds',grid,...
            'validationScore',quality);
if useSets, info.setThreshold=gate; info.setCount=size(sets,2); end
end

function gate=choose_gate(base,Z,sets,rates)
% Require an exact-match gain on the inner validation rows. Limit the
% possible micro-F1 reduction there to one percentage point.
[v,j]=max(rates,[],1);
gate=Inf; old=measurement(base,Z); best=sum(old);
for cut=[.5 .4 .3 .2 .1 .05]
    P=base; use=v>=cut; P(:,use)=sets(:,j(use));
    now=measurement(P,Z);
    if now(1)>old(1) && now(3)>=old(3)-.01 && sum(now)>best
        gate=cut; best=sum(now);
    end
end
end

function q=measurement(P,Z)
err=P~=Z;
q=[1-nnz(any(err,1))/size(P,2) 1-nnz(err)/numel(P) ...
    2*nnz(P & Z)/max(1,nnz(P)+nnz(Z))];
end

function [S,sets,rates]=fit_predict(X,Y,T,K,useSets)
% Binary features use cosine geometry. Scale real columns by training
% dispersion. The OPLS step centers the design without densifying it.
[n,d]=size(X); L=size(Y,1); sets=[];
binary=nnz(X)==nnz(X==1);
if binary
    if useSets && nnz(X)<.05*numel(X)
        X=sparse(X); T=sparse(T);
    end
    X=row_normalize(X); T=row_normalize(T);
else
    sd=full(std(X,0,1));
    keep=sd>0 & full(max(X,[],1)~=min(X,[],1));
    weights=zeros(size(sd));
    weights(keep)=1./(sd(keep)*sqrt(nnz(keep)));
    X=scale_columns(X,weights); T=scale_columns(T,weights);
    if useSets && any(keep) && n*max(d,192)<=2^22
        [X,T]=radial_features(X,T,nnz(keep));
    end
end
% Share the supervised projection and all ridge solves across labels
% and set targets. Bound the unique-row work to small label spaces.
if useSets && L<=128 && n*max(L,64)<=2^22
    [patterns,~,group]=unique(full(logical(Y')),'rows');
    counts=accumarray(group,1);
    [freq,ids]=sort(counts,'descend');
    m=min(64,nnz(freq>=3));
    if m
        sets=double(patterns(ids(1:m),:)');
        target=sparse(1:n,group,1,n,numel(ids));
        Y=[Y;full(target(:,ids(1:m))')];
    end
end
if useSets && binary && issparse(X) && d<=n
    [X,T]=sparse_opls(X,T,Y);
else
    [X,T]=DRwrapper(X,T,Y,'OPLS');
end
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
rates=S(L+1:end,:); S=S(1:L,:);
end

function [A,B]=sparse_opls(X,T,Y)
% Center Gram and cross-products algebraically. Sparse indicators keep
% large label matrices out of the dense sample-by-label workspace.
n=size(X,1); d=size(X,2);
mu=full(mean(X,1));
G=full(X'*X)-n*(mu'*mu);
G(1:d+1:end)=G(1:d+1:end)+1;
F=full(X'*sparse(Y'))-mu'*full(sum(Y,2))';
R=chol((G+G')/2);
P=R\(R'\F);
M=P'*F;
[V,D]=eig((M+M')/2);
[s,idx]=sort(diag(D),'descend');
k=min([50,d,n-1,nnz(s>size(M,1)*eps(max(1,max(abs(s)))))]);
if k==0
    A=zeros(n,1); B=zeros(size(T,1),1);
else
    W=P*bsxfun(@rdivide,V(:,idx(1:k)),sqrt(s(1:k))');
    [~,loc]=max(abs(W),[],1);
    W=bsxfun(@times,W,sign(W(loc+(0:k-1)*d)));
    A=X*W; B=T*W;
end
end

function [X,T]=radial_features(X,T,count)
% Bounded Nyström coordinates. Landmarks depend only on training rows.
mu=full(mean(X,1)); limit=4/sqrt(count);
X=max(-limit,min(limit,bsxfun(@minus,full(X),mu)));
T=max(-limit,min(limit,bsxfun(@minus,full(T),mu)));
n=size(X,1); r=min(n,192);
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(1,'twister'); ix=randperm(n,r);
C=X(ix,:); dist=sum(C.^2,2)';
F=exp(-.7*max(0,bsxfun(@plus,sum(X.^2,2),dist)-2*X*C'));
H=exp(-.7*max(0,bsxfun(@plus,sum(T.^2,2),dist)-2*T*C'));
G=F(ix,:); R=chol((G+G')/2+1e-7*eye(r));
X=[.55*X 1.5*(F/R)]; T=[.55*T 1.5*(H/R)];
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
