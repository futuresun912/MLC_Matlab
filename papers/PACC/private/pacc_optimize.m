function [W,b,c,stats]=pacc_optimize(X,Y,P,lambda,steps,tol,warm)
% Minimize sum(log(1+exp(z))-y*z) + lambda/2 * ||slopes||^2.
% One binary response per column. P{k}(:,j) is the kth parent of j.
if isstruct(X), design=X; else, design=pacc_design(X,Y,lambda); end
X=design.X; xmean=design.mean; mu=design.offset; varX=design.variance;
U=design.factor;
[n,d]=size(X); L=size(Y,2); r=numel(P);
pr=mean(Y,1); constant=pr==0 | pr==1;
prior=max(.5/(n+1),min(1-.5/(n+1),pr));
B=[log(prior./(1-prior));zeros(d+r,L)]; Z=repmat(B(1,:),n,1);
% For a constant column the unpenalized intercept has no finite optimum.
B(1,constant)=sign(pr(constant)-.5)*35;Z(:,constant)=repmat(B(1,constant),n,1);
prob=1./(1+exp(-Z));
curv=n*prior.*(1-prior);

diagH=[curv;varX*curv+lambda;zeros(r,L)];
for k=1:r
    q=mean(P{k},1);
    diagH(1+d+k,:)=curv.*q.*(1-q)+lambda;
end
mem=8; S=cell(1,mem); H=S; rho=S; alpha=S; count=0;
f=sum(max(Z,0)+log1p(exp(-abs(Z)))-Y.*Z,1);
if nargin>=7 && ~isempty(warm)
    % Start the pair fit from the matching no-parent solution. The
    % convergence threshold stays anchored at the intercept-only fit.
    base=warm.base;
    for k=1:r, base=max(base,abs(sum(P{k}.*(prob-Y),1))); end
    B(2:1+d,:)=warm.W;
    B(1,:)=warm.b+xmean*warm.W;
    Z=X*warm.W+(warm.b+(xmean-mu)*warm.W);
    prob=1./(1+exp(-Z));
    f=sum(max(Z,0)+log1p(exp(-abs(Z)))-Y.*Z,1)+.5*lambda*sum(warm.W.^2,1);
    g=grad(prob-Y,B);
else
    g=grad(prob-Y,B);
    base=max(1,max(abs(g),[],1));
end
initialNorm=base;
criterion=tol*base;
iter=zeros(1,L); start=f;
% Discard solved columns in batches. Keep per-response stopping diagnostics.
allB=B; allF=f; rel=zeros(1,L); allConstant=constant;
index=1:L;
for t=1:steps
    live=~constant & max(abs(g),[],1)>criterion;
    if ~any(live), break; end
    if L>=2 && (nnz(live)<=.8*L || nnz(live)==1)
        done=index(~live);
        allB(:,done)=B(:,~live); allF(done)=f(~live);
        rel(done)=max(abs(g(:,~live)),[],1)./base(~live);
        index=index(live); L=numel(index);
        Y=Y(:,live); Z=Z(:,live); B=B(:,live); g=g(:,live);
        curv=curv(live); diagH=diagH(:,live);
        base=base(live); criterion=criterion(live);
        constant=constant(live); f=f(live);
        for i=1:count
            S{i}=S{i}(:,live); H{i}=H{i}(:,live); rho{i}=rho{i}(live);
        end
        for h=1:r, P{h}=P{h}(:,live); end
        live=true(1,L);
    end
    iter(index(live))=t;
    D=g;
    for i=count:-1:1
        alpha{i}=rho{i}.*sum(S{i}.*D,1);
        D=D-H{i}.*alpha{i};
    end
    if count>0
        numerator=sum(S{count}.*H{count},1);
        denominator=sum(H{count}.*scale(H{count}),1);
        gamma=max(1e-3,min(20,numerator./max(realmin,denominator)));
        gamma(denominator==0)=1;
        D=scale(D).*gamma;
    else
        D=scale(D);
    end
    for i=1:count
        D=D+S{i}.*(alpha{i}-rho{i}.*sum(H{i}.*D,1));
    end
    D(:,~live)=0;
    dz=X*D(2:1+d,:)+(D(1,:)-mu*D(2:1+d,:));
    for k=1:r, dz=dz+P{k}.*D(1+d+k,:); end

    decrease=sum(g.*D,1);
    % Roundoff in a nearly singular history cannot reverse the descent.
    fallback=live & (decrease<=0 | ~isfinite(decrease));
    if any(fallback)
        D(:,fallback)=g(:,fallback)./diagH(:,fallback);
        dz(:,fallback)=X*D(2:1+d,fallback)+(D(1,fallback)-mu*D(2:1+d,fallback));
        for k=1:r, dz(:,fallback)=dz(:,fallback)+P{k}(:,fallback).*D(1+d+k,fallback); end
        decrease(fallback)=sum(g(:,fallback).*D(:,fallback),1);
    end
    a=ones(1,L);
    ft=f; todo=find(live);
    for bt=1:50
        z=Z(:,todo)-dz(:,todo).*a(todo);
        ft(todo)=sum(max(z,0)-Y(:,todo).*z+log1p(exp(-abs(z))),1)+ ...
            .5*lambda*sum((B(2:end,todo)-D(2:end,todo).*a(todo)).^2,1);
        bad=~isfinite(ft(todo)) | ft(todo)>f(todo)-.0001*a(todo).*decrease(todo)+4*eps(f(todo));
        todo=todo(bad);
        if isempty(todo), break; end
        a(todo)=a(todo)*.5;
    end
    if ~isempty(todo), a(todo)=0; ft(todo)=f(todo); end
    f=ft; jump=-D.*a; B=B+jump; Z=Z-dz.*a;
    g2=grad(1./(1+exp(-Z))-Y,B);
    delta=g2-g;
    g=g2;
    if count==mem
        S=S([2:mem 1]); H=H([2:mem 1]); rho=rho([2:mem 1]);
    else
        count=count+1;
    end
    denom=sum(jump.*delta,1);
    good=denom>1e-18;
    rho{count}=zeros(1,L);rho{count}(good)=1./denom(good);
    S{count}=jump; H{count}=delta;
end
allB(:,index)=B; allF(index)=f;
rel(index)=max(abs(g),[],1)./base;
W=allB(2:1+d,:); b=allB(1,:)-xmean*W; c=allB(2+d:end,:);
residual=rel;
stats=struct('initialNorm',initialNorm,'iterations',iter,'gradient',residual, ...
    'converged',residual<=tol & ~allConstant,'constant',allConstant, ...
    'initialLoss',start,'loss',allF);
    function z=grad(R,A)
        v=sum(R,1);
        z=[v;X'*R-mu'*v;zeros(r,L)];
        for h=1:r, z(1+d+h,:)=sum(P{h}.*R,1); end
        z(2:end,:)=z(2:end,:)+lambda*A(2:end,:);
        z(:,constant)=0;
    end
    function V=scale(G)
        V=G./diagH;
        if ~isempty(U)
            V(2:1+d,:)=(U\(U'\G(2:1+d,:)))./curv;
        end
    end
end
