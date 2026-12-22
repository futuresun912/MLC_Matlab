function test_mlc()
%TEST_MLC End-to-end tests. Requires only MATLAB or GNU Octave.
root=fileparts(fileparts(mfilename('fullpath')));
oldpath=path; state=rng;
cleanup=onCleanup(@()restore(oldpath,state)); %#ok<NASGU>
addpath(root,fullfile(root,'evaluation'),genpath(fullfile(root,'method')));
test_chains(); test_reduction(); test_local(); test_kernel_speed(); test_papers(); test_fold_selection();
rng(7001,'twister');
test_metrics();
test_clustering();
test_kernel();
test_protocol();
fprintf('PASS metrics, clustering, kernel calibration, data splits and the original seven methods.\n');
end

function test_metrics()
for dims={[1 15],[12 1],[7 31],[3 6]}
    n=dims{1}(2); L=dims{1}(1);
    Y=rand(L,n)<.4; H=rand(L,n)<.3; S=randi(4,L,n);
    [e,h,m,u,c]=Evaluation(H,Y);
    assert(abs(e-mean(all(H==Y,1)))<1e-12 && abs(h-mean(H(:)==Y(:)))<1e-12);
    assert(abs(m-mean(2*sum(H&Y,2)./max(1,sum(Y,2)+sum(H,2))))<1e-12);
    assert(abs(u-2*nnz(H&Y)/max(1,nnz(Y)+nnz(H)))<1e-12);
    assert(isequal(c.fp,sum(H&~Y,2)) && isequal(c.fn,sum(Y&~H,2)));
    [a,b,d,f]=Evaluation(2*double(H)-1,sparse(Y));
    assert(isequal([a b d f],[e h m u]));
    assert(Exact_match(H,Y)==e && Hamming_score(H,Y)==h && MicroFMeasure(Y,H)==u);
    [~,~,~,lm]=LabelBasedMeasure(Y,H); [~,~,~,em]=ExampleBasedMeasure(Y,H);
    assert(isequal(lm,m) && isfinite(em));
    total=0; ap=0; count=0;
    for i=1:n
        pos=S(Y(:,i),i); neg=S(~Y(:,i),i);
        if isempty(pos)||isempty(neg), continue; end
        count=count+1;
        total=total+nnz(bsxfun(@gt,pos,neg'))/(numel(pos)*numel(neg));
        [~,j]=sort(S(:,i),'descend'); ranks=find(Y(j,i));
        ap=ap+mean((1:numel(pos))'./ranks(:));
    end
    assert(abs(Average_precision(S,Y)-ap/max(count,1))<1e-12);
    assert(abs(Ranking_score(S,Y)-total/max(count,1))<1e-12);
end
assert(Ranking_score([1;1],[1;0])==0);
assert(Average_precision([1;1],[1;0])==1);
[e,h,m,u]=Evaluation(zeros(3),zeros(3));
assert(isequal([e h m u],[1 1 0 0]));
assert(MicroFMeasure([1 0],[0 1])==0);
reject(@()Evaluation(.5,0)); reject(@()Evaluation(1,[0 1]));
reject(@()Evaluation(0,NaN)); reject(@()Ranking_score([1;NaN],[0;1]));
end

function test_clustering()
for kind={'sqeuclidean','cosine'}
    [ids,C,~,s,D]=litekmeans(sparse(8,2),7,'Distance',kind{1},'Replicates',2);
    assert(numel(unique(ids))==7 && all(isfinite([C(:);s(:);D(:)])));
end
X=[zeros(8,2);ones(8,2);ones(8,2)*4];
Y=double(rand(7,24)<.3); Y(end,:)=0; T=X([1 9 17],:);
for model={@CCridge,@metaCC,@BRridge,@EnMLC,@EMLC}
    before=rng;[H,S]=CBMLC(X,Y,T,3,model{1});
    assert(isequal(size(H),[7,3]) && all(isfinite(S(:))) && ~any(H(end,:)));
    for i=1:3
        rng(before); [h,s]=CBMLC(X,Y,T(i,:),3,model{1});
        assert(isequal(H(:,i),h) && max(abs(S(:,i)-s))<1e-10);
    end
end
assert(~any(any(CBMLC(X,zeros(4,24),T,8,@CCridge))));
assert(isequal(size(CLMLC(X,Y,T([],:),5,@metaCC)),[7 0]));
end

function test_kernel()
X=double(rand(35,6)<.42); T=X([1 3 8 12],:);
Y=double(rand(4,35)<.35);Y(1,:)=0;Y(2,:)=1;
before=rng; [H,S,d]=KernelBR(sparse(X),Y,T,13);
assert(isequal(rng,before) && all(H(2,:)==1) && all(H(1,:)==0));
[H2,S2]=KernelBR(X,Y,T(1,:),13);
assert(isequal(H2,H(:,1)) && max(abs(S2-S(:,1)))<1e-9);
assert(all(d.leverage>=0 & d.leverage<1));
% Explicit leave-one-out refits, holding the training feature map fixed.
A=bsxfun(@rdivide,X,max(1,sqrt(sum(X.^2,2))));
G=A*A(d.centers,:)'; G=1+.8*G+.2*G.^2;
F=G/chol(G(d.centers,:)+1e-8*eye(13));
P=zeros(size(Y));
for i=1:size(X,1)
    tr=(1:size(X,1))~=i; V=F(tr,:);
    W=(V'*V+.18*eye(13))\(V'*Y(:,tr)');
    P(:,i)=(F(i,:)*W)';
end
for i=1:numel(d.thresholds)
    b=P>=d.thresholds(i);
    assert(abs(MicroFMeasure(Y,b)-d.looMicro(i))<1e-10);
end
assert(isequal(KernelBR(zeros(4),zeros(3,4),zeros(2,4)),zeros(3,2)));
assert(isequal(size(KernelBR(ones(4),ones(3,4),zeros(0,4))),[3 0]));
end

function test_protocol()
q=struct('data',randn(67,9),'target',double(rand(8,67)<.26));
o=struct('folds',3,'maxRows',51,'seed',17,'storePredictions',true,'verbose',false);
o.methods={'CC','CBMLC','CC_DR','CPLST','CLMLC','BR','KernelBR'};
state=rng; [mu,se,raw,info]=mlc_benchmark(q,o);
assert(isequal(state,rng) && all(isfinite([mu(:);se(:)])));
assert(isequal(size(raw),[5 3 7]) && numel(unique(info.rows))==51);
assert(isequal(accumarray(info.fold(:),1),[17;17;17]));
for j=1:numel(o.methods)
    for k=1:3
        ix=info.fold==k;
        [a,b,c,d]=Evaluation(info.predictions{j}(:,ix),q.target(:,info.rows(ix)));
        assert(isequal([a;b;c;d],raw(2:end,k,j)));
    end
end
o.methods=fliplr(o.methods);
[~,~,other]=mlc_benchmark(q,o);
assert(isequal(raw(2:end,:,:),other(2:end,:,end:-1:1)));
x=struct('train_data',q.data(1:61,:),'train_target',2*q.target(:,1:61)-1,...
    'test_data',q.data(62:end,:),'test_target',2*q.target(:,62:end)-1);
[~,se,~,first]=mlc_benchmark(x,o); x.test_target=-x.test_target;
[~,~,~,second]=mlc_benchmark(x,o);
assert(isequal(first.predictions,second.predictions) && all(isnan(se(:))));
assert(sum(first.fold==0)==61 && nnz(first.fold)==6);
reject(@()mlc_benchmark(q,struct('method','CC')));
reject(@()mlc_benchmark(q,struct('folds',72)));
assert(isequal(rng,state));
end

function reject(fn)
try
    fn();
catch
    return;
end
error('MLC:Test','Invalid arguments accepted.');
end

function restore(oldpath,state)
path(oldpath); rng(state);
end
