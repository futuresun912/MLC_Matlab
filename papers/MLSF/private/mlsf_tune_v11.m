function d = mlsf_tune_v11(m,X,Y,V,T,S,r,cachedLogits)
%MLSF_TUNE_V11 Tune only on the outer training set's calibration partition.
% The decision penalty governs bit errors relative to the positive count.
% Keep the original decoder as the first candidate for exact ties.
d=struct('mix',0,'weight',.5,'force',m.nonempty,'validationRows',size(T,2));
[N,D]=size(X);
L=size(Y,1);
ids=round(linspace(1,size(V,1),min(size(V,1),768)));
V=V(ids,:);
T=logical(T(:,ids));
scores=S(:,ids);
m.ranking=r;
base=r.intercept+r.slope.*(scores-r.center);
R=mlsf_rank_apply(m,scores);
if N>=256 && L>=32 && nnz(X)<=.15*N*D && nnz(X)==nnz(X==1) && sum(m.prior)>=2
    if nargin>=8 && ~isempty(cachedLogits)
        z=cachedLogits(:,ids);
    else
        h=mlsf_evidence_v11(m,X,Y);
        z=mlsf_logit_v11(m,h,V);
    end
    best=rank_cost(R,T);
    for w=[1/3 2/3]
        trial=1./(1+exp(-((1-w)*base+w*z)));
        trial(m.prior==0,:)=0;
        trial(m.prior==1,:)=1;
        q=rank_cost(trial,T);
        if q<best-1e-4
            best=q;
            d.mix=w;
            R=trial;
        end
    end
end
% Calibrate a single penalty per model. A zero-length prediction can
% avoid a forced error when no label has credible evidence.
if numel(T)<512 || ~any(T(:)), return; end
best=utility(MLSF_decode(R,d.force,.5),T);
for w=[.5 1 1.5 2]
    if w==.5 && ~d.force, continue; end
    value=utility(MLSF_decode(R,false,w),T);
    if value>best+1/sqrt(numel(T))
        best=value;
        d.weight=w;
        d.force=false;
    end
end
end

function v=utility(P,T)
k=sum(P,1)+sum(T,1);
tp=2*sum(P & T,1);
rel=sum(k-tp)/max(1,nnz(T));
v=.5*(mean(tp./max(1,k))+sum(tp)/max(1,sum(k)))-.5*rel-max(0,rel-1);
end

function v=rank_cost(P,T)
% Pairwise ranking surrogate (stable order on exact ties) plus top-label
% risk and per-positive log loss to discourage extreme calibration.
[L,n]=size(P);
[~,idx]=sort(P,1,'descend');
positive=T(idx+L*(0:n-1));
k=sum(T,1);
errors=sum((1:L)'.*positive,1)-k.*(k+1)/2;
logloss=-sum(log(max(eps,P(T))))-sum(log(max(eps,1-P(~T))));
v=mean(errors./max(1,k.*(L-k)))+.1*mean(~positive(1,:))+.015*logloss/max(1,nnz(T));
end
