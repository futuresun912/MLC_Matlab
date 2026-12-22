function fit=pacc_logit(X,Y,parents,lambda,steps,tol)
% Parallel, per-label limited-memory BFGS for Eq. 12.
% Each column has its own parent design, inverse Hessian and line search.
% A shared change of coordinates accelerates correlated dense problems.
[n,d]=size(X); L=size(Y,2); Y=full(double(Y));
r=max(cellfun(@numel,parents));
P=cell(1,r); valid=false(r,L);
for k=1:r
    a=find(cellfun(@numel,parents)>=k);
    valid(k,a)=true;
    P{k}=zeros(n,L);
    P{k}(:,a)=Y(:,cellfun(@(v)v(k),parents(a)));
end
[W,b,c,diag]=pacc_optimize(X,Y,P,lambda,steps,tol);
c(~valid)=0;
fit=struct('W',W,'b',b,'c',c,'diagnostics',diag);
end
