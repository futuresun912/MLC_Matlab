function test_fold_selection()
%TEST_FOLD_SELECTION Verify explicit partitions, train-only selection and seeds.
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
addpath(root,genpath(fullfile(root,'method')));
rng(102,'twister');
d=struct('data',sparse(randn(64,9)),'target',double(rand(5,64)<.35));
ids=mod(0:63,4)+1;
o=struct('methods',{{'BR','CC'}},'foldId',ids','maxRows',18,'seed',5,...
    'selector',@selector,'featureCount',4,'storePredictions',true,'verbose',false);
before=rng;
[~,~,~,info]=mlc_benchmark(d,o);
assert(isequal(before,rng) && isequal(info.fold,ids) && isequal(info.rows,1:64));
for k=1:4
    test=ids==k;
    q=selector(d.data(~test,:),d.target(:,~test));
    cols=q(1:o.featureCount);
    assert(isequal(info.columns{k},cols) && info.selectionSeconds(k)>=0);
    H=BRridge(d.data(~test,cols),d.target(:,~test),d.data(test,cols));
    assert(isequal(info.predictions{1}(:,test),H));
end
o.methods=fliplr(o.methods);
[~,~,~,b]=mlc_benchmark(d,o);
assert(isequal(info.predictions,b.predictions(end:-1:1)));
% A change to fold 1's test responses must leave that fold unchanged.
d.target(:,ids==1)=1-d.target(:,ids==1);
[~,~,~,b]=mlc_benchmark(d,o);
assert(isequal(info.columns{1},b.columns{1}));
assert(isequal(info.predictions{2}(:,ids==1),b.predictions{1}(:,ids==1)));
for bad={zeros(1,64),1:63,2:65,ones(1,64),[1 2 4*ones(1,62)]}
    u=o;u.foldId=bad{1};reject(@()mlc_benchmark(d,u));
end
u=o;u.folds=5;reject(@()mlc_benchmark(d,u));
u=o;u.selector=@(X,Y)ones(1,size(X,2));reject(@()mlc_benchmark(d,u));
u=o;u.featureCount=10;reject(@()mlc_benchmark(d,u));
u=o;u.selector=[];reject(@()mlc_benchmark(d,u));
u=o;u.featureCount=0;reject(@()mlc_benchmark(d,u));
u=o;u.foldId=[];u.methods={'ShrinkCLMLC','SetCLMLC'};u.folds=2;u.maxRows=Inf;
[~,~,~,b]=mlc_benchmark(d,u);
assert(isequal(b.seeds(:,1),b.seeds(:,2)));
assert(isequal(before,rng));
fprintf('PASS explicit fold IDs, shared ranking, train-only labels and paired seeds.\n');
end

function order=selector(X,Y)
[~,order]=sort(sum(abs(full(Y*X)),1)','descend');
end

function reject(fn)
try
    fn();
catch
    return
end
error('MLC:Test','Invalid selector or partition accepted.');
end

function reset_session(saved,state)
path(saved); rng(state);
end
