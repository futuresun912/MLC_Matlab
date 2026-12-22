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
% The set variant changes only training and decoding. No query may alter
% another row's scores, clustering, landmarks or held-out tuning choices.
X=randn(91,12); T=randn(8,12);
Y=double([X(:,1)>0,X(:,2)>0,X(:,1)<0,zeros(91,1)])';
Y(:,1:12)=repmat([1 1 0 0;1 0 1 0;0 0 1 1;0 0 0 0],1,3);
before=rng; [h,s,e]=ShrinkCLMLC(X,Y,T,3,'sets');
assert(e.setCount==4 && all(any(h,1)) && ~any(h(4,:)));
rng(before); [p,r,b]=ShrinkCLMLC(X,Y,T([5 2],:),3,'sets');
assert(isequal(p,h(:,[5 2])) && norm(r-s(:,[5 2]),'fro')<1e-9 && isequal(e,b));
rng(before); p=ShrinkCLMLC(X,Y,zeros(0,12),3,'sets');
assert(isequal(size(p),[4 0]));
assert(isequal(ShrinkCLMLC(zeros(24,3),zeros(2,24),ones(2,3),5,'sets'),zeros(2)));
% On a constant design all three label means exceed .5, but the
% most common set has two labels. Verify the acceptance and rejection
% paths using known responses on the training-only validation split.
before=rng; v=randperm(70,14); tr=true(1,70); tr(v)=false;
Y=zeros(3,70);
Y(:,tr)=[repmat([1;1;0],1,25) repmat([1;0;1],1,20) repmat([0;1;1],1,11)];
Y(:,v)=repmat([1;1;0],1,14);
rng(before); [h,~,d]=ShrinkCLMLC(zeros(70,1),Y,zeros(1,1),1,'sets');
assert(d.setThreshold==.4 && isequal(h,[1;1;0]));
Y(:,v)=1;
rng(before); [h,~,d]=ShrinkCLMLC(zeros(70,1),Y,zeros(1,1),1,'sets');
assert(isinf(d.setThreshold) && all(h));
% Unique training labels disable templates. With a single cluster and
% binary inputs the sparse and dense OPLS solutions agree.
X=double(rand(18,7)<.35); T=double(rand(3,7)<.4);
Y=eye(18);
[~,a,d]=ShrinkCLMLC(sparse(X),sparse(Y),T,1,'sets');
[~,b]=ShrinkCLMLC(X,Y,T,1);
assert(d.setCount==0 && isinf(d.setThreshold) && norm(a-b,'fro')<1e-8);
fprintf('PASS set prediction, sparse OPLS, global and local ridge blend, calibration refit and query independence.\n');
end

function S=reference(X,Y,T)
A=[ones(size(X,1),1) X]; Q=[ones(size(T,1),1) T];
R=.1*eye(size(A,2)); R(1,1)=0;
S=(Q*((A'*A+R)\(A'*Y')))';
end

function restore(oldpath,state)
path(oldpath); rng(state);
end
