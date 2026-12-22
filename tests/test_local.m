function test_local()
%TEST_LOCAL Verify the shrinkage fit and the nested calibration split.
root=fileparts(fileparts(mfilename('fullpath')));
oldpath=path; state=rng;
cleanup=onCleanup(@()restore(oldpath,state)); %#ok<NASGU>
addpath(genpath(fullfile(root,'method')));
rng(312,'twister');

% Independent small-data check against intercept-augmented normal equations.
X=double(rand(18,11)<.45); T=double(rand(8,11)<.45);
Y=double(rand(6,18)<.3); Y(:,1)=0;
before=rng; [H,S,d]=ShrinkCLMLC(X,Y,T,3);
assert(d.threshold==.5 && isempty(d.validationRows) && all(isnan(d.validationScore)));
assert(isequal(H,double(S>=.5)));
rng(before);
A=bsxfun(@rdivide,X,max(1,sqrt(sum(X.^2,2))));
B=bsxfun(@rdivide,T,max(1,sqrt(sum(T.^2,2))));
[A,B]=DRwrapper(A,B,Y,'OPLS');
[A,B]=mlc_pca(A,B,.8);
[ids,C]=litekmeans(A,3,'MaxIter',50);
G=reference(A,Y,B);
for i=1:size(B,1)
    [~,c]=min(sum(bsxfun(@minus,C,B(i,:)).^2,2));
    rows=(ids==c); m=nnz(rows);
    local=reference(A(rows,:),Y(:,rows),B(i,:));
    w=m/(m+2*(size(A,2)+1));
    assert(max(abs(S(:,i)-w*local-(1-w)*G(:,i)))<1e-9);
end

% A calibration split of 23 rows leaves 18 for fitting, so the public API
% can reproduce that inner fit exactly without another calibration split.
X=randn(23,9); T=randn(7,9); Y=double(rand(7,23)<.35);
Y(end,:)=0; Y(1,~any(Y,1))=1;
before=rng; [H,S,d]=ShrinkCLMLC(X,Y,T,4);
assert(all(any(H,1)) && ~any(H(end,:)) && all(isfinite(S(:))));
rng(before);
val=randperm(23,5); tr=true(1,23); tr(val)=false;
assert(isequal(d.validationRows,val));
[~,pred]=ShrinkCLMLC(X(tr,:),Y(:,tr),X(val,:),4);
Z=Y(:,val); active=find(any(Y(:,tr),2));
for j=1:numel(d.thresholds)
    P=pred>=d.thresholds(j);
    for i=find(~any(P,1))
        [~,k]=max(pred(active,i)); P(active(k),i)=true;
    end
    f=2*nnz(P & Z)/max(1,nnz(P)+nnz(Z));
    assert(abs(d.validationScore(j)-(f+mean(all(P==Z,1)))/2)<1e-12);
end
[~,best]=max(d.validationScore);
assert(d.threshold==d.thresholds(best));

% Adding unrelated queries cannot change the learned split or scores.
rng(before); [p,s,e]=ShrinkCLMLC(X,Y,T(3,:),4);
assert(isequal(d,e) && isequal(p,H(:,3)) && max(abs(s-S(:,3)))<1e-10);
assert(isequal(size(ShrinkCLMLC(X,Y,T([],:),4)),[7 0]));
assert(isequal(ShrinkCLMLC(ones(1,3),[0;1],zeros(2,3),10),[0 0;1 1]));
assert(isequal(ShrinkCLMLC(zeros(24,2),zeros(2,24),ones(3,2)),zeros(2,3)));
[~,a]=ShrinkCLMLC(X(1:18,:),Y(:,1:18),T,1);
[~,b]=ShrinkCLMLC(sparse(X(1:18,:)),sparse(Y(:,1:18)),sparse(T),1);
assert(max(abs(a(:)-b(:)))<1e-9);
fprintf('PASS global and local ridge blend, calibration refit and query independence.\n');
end

function S=reference(X,Y,T)
A=[ones(size(X,1),1) X]; Q=[ones(size(T,1),1) T];
R=.1*eye(size(A,2)); R(1,1)=0;
S=(Q*((A'*A+R)\(A'*Y')))';
end

function restore(oldpath,state)
path(oldpath); rng(state);
end
