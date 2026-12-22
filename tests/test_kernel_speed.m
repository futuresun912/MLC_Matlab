function test_kernel_speed()
%TEST_KERNEL_SPEED Check the optimized paths without timing assertions.
root=fileparts(fileparts(mfilename('fullpath')));
oldpath=path;
cleanup=onCleanup(@()path(oldpath)); %#ok<NASGU>
addpath(fullfile(root,'method','ProTrans'));
state=rng;
% Compare continuous scores and leverage with an explicit row-oriented
% feature map. Include duplicate landmarks and a constant predictor.
n=29; r=17; lambda=.18;
X=reshape(sin((1:6*n).^2),n,6);
X(1:16,:)=repmat(X(1,:),16,1); X(:,end)=4;
T=[X(1,:);-X(3,:);X(20:26,:)];
Y=double(bsxfun(@lt,mod(1:n,7),[2;3;4]));
[H,S,d]=KernelBR(X,Y,T,r,lambda);
mu=mean(X(:,1:5),1); scale=std(X(:,1:5),0,1)*sqrt(5);
Z=bsxfun(@rdivide,bsxfun(@minus,[X(:,1:5);T(:,1:5)],mu),scale);
C=Z(d.centers,:); K=zeros(size(Z,1),r);
for j=1:r
    delta=bsxfun(@minus,Z,C(j,:));
    D=sum(delta.^2,2);
    K(:,j)=1+.5*exp(-D)+.35*exp(-D/4)+.15*(Z*C(j,:)');
end
F=K/chol(K(d.centers,:)+1e-8*eye(r));
A=F(1:n,:); B=F(n+1:end,:);
P=(A'*A+lambda*eye(r))\A';
ref=(B*P*Y')';
assert(max(abs(S(:)-ref(:)))<1e-8);
assert(max(abs(d.leverage-diag(A*P)))<1e-8);
assert(isequal(H,double(S>=d.threshold)));
% Eight 4,096-column blocks fill the 64 MiB cache. The last column must
% use the combined triangular factor. With all zero inputs the induced
% kernel is constant, so the entire smoother is known in closed form.
n=2^15+1; r=256;
Y=double(mod(1:n,3)==0);
[~,S,d]=KernelBR(sparse(n,1),Y,zeros(2,1),r,lambda);
rho=r/(r+1e-8);
a=rho/(lambda+n*rho);
assert(max(abs(d.leverage-a))<1e-10);
assert(max(abs(S-a*sum(Y)))<1e-9);
% The nonempty fallback must not select an absent class when both
% observed classes have negative scores on a far-away query.
Y=[0 0 0 0; 1 0 1 1; 0 1 1 1];
[H,S]=KernelBR([1;4;9;16],Y,[-1e5;-1e5]);
assert(all(all(S(2:3,:)<0)) && ~any(H(1,:)) && all(sum(H,1)==1));
assert(isequal(state,rng));
fprintf('PASS KernelBR feature reuse, leverage and out-of-cache prediction.\n');
end
