function [weights,report]=pacc_cmi(X,Y,o)
% Eq. 9. Hold back a fraction of the OUTER TRAINING data only.
n=size(X,1); L=size(Y,2);
state=rng; done=onCleanup(@()rng(state)); %#ok<NASGU>
rng(o.seed,'twister'); ix=randperm(n); h=max(1,round(n*o.holdout));
iv=ix(1:h); it=ix(h+1:end); A=Y(it,:);
[Z,scale]=pacc_scale(X(it,:),[],o.categorical); V=pacc_scale(X(iv,:),scale);
design=pacc_design(Z,A,o.lambda);
[W,b,~,base]=pacc_optimize(design,A,{},o.lambda,o.structureSteps,o.structureTolerance);
worst=max(base.gradient);
baseCapped=nnz(~base.constant & ~base.converged);
z=V*W+b; p=1./(1+exp(-z));
[j,k]=find(~eye(L));
directed=zeros(L);
% Capping the working batch bounds the L-BFGS histories and holdout arrays.
block=min(128,max(1,floor(75000/(size(Z,2)+1))));
out=0;
for start=1:block:numel(j)
    t=start:min(start+block-1,numel(j));
    child=j(t); par=k(t);
    warm=struct('W',W(:,child),'b',b(:,child),'base',base.initialNorm(child));
    [B,a,c,r]=pacc_optimize(design,A(:,child),{A(:,par)},o.lambda, ...
        o.structureSteps,o.structureTolerance,warm);
    worst=max(worst,max(r.gradient));
    out=out+nnz(~r.converged & ~r.constant);
    z0=V*B+a; z1=z0+c;
    pk=p(:,par); zj=z(:,child);
    gain=(1-pk).*kl(z0,zj)+pk.*kl(z1,zj);
    directed(sub2ind([L L],child,par))=mean(gain,1);
end
weights=(directed+directed')/2;
% Ignore weak artifacts caused by finite solver tolerances for constants.
fixed=all(A==0,1) | all(A==1,1);
weights(fixed,:)=0; weights(:,fixed)=0;
report=struct('method','conditional','holdoutRows',h,'orderedPairs',numel(j), ...
              'iterationLimitHits',out,'baseLimitHits',baseCapped,'maxGradient',worst, ...
              'conditionalWeights',directed);
end
function D=kl(u,v)
% Bernoulli KL in natural parameters, stable even for saturated logits.
softplus=@(x)max(x,0)+log1p(exp(-abs(x)));
D=max(0,softplus(v)-softplus(u)+(u-v)./(1+exp(-u)));
end
