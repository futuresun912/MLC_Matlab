function [q,r,u]=pacc_auxpredict(aux,Z)
if aux.binary
    Z=spdiags(1./max(1e-12,sqrt(full(sum(Z.^2,2)))),0,size(Z,1),size(Z,1))*Z;
else
    Z=max(-5,min(5,full(Z)))/sqrt(max(1,size(Z,2)));
end
r=min(1,max(0,pacc_gram(aux,Z)*aux.beta));u=[];
if aux.local
    u=zeros(size(r));
    for i=1:96:size(Z,1)
        ix=i:min(i+95,size(Z,1)); A=Z(ix,:);
        D=sum(A.^2,2)+aux.lengths-2*A*aux.train';
        k=12;
        if exist('mink','builtin')==5
            [s,j]=mink(D,k,2);
        else
            [s,j]=pacc_topk(D,k);
        end
        w=exp(-6*(s-s(:,1))); w=w./sum(w,2);
        H=sparse(repmat((1:numel(ix))',k,1),j(:),w(:),numel(ix),aux.n);
        u(ix,:)=full(H*aux.targets);
    end
    q=.1*r+.9*u;
else
    q=r;
end
end
