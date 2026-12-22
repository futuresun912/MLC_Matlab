function test_papers()
%TEST_PAPERS Verify conventions, model reuse and test-label isolation.
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
addpath(root);
d=load(fullfile(root,'data','flags.mat'));
X=double(d.data(1:120,:)); Y=double(d.target(:,1:120)>0);
T=double(d.data(121:134,:)); Z=double(d.target(:,121:134)>0);
names={'PACC','PACCLDF','MLSF','CLMLC_V13','oCC','EoCC'};
s=struct('train_data',X,'train_target',Y,'test_data',T,'test_target',1-Z);
o=struct('methods',{names},'storePredictions',true,'verbose',false,'seed',17);
before=path; seed=rng;
[~,~,~,info]=mlc_benchmark(s,o);
assert(isequal(seed,rng) && strcmp(before,path));
for j=1:numel(names)
    [H,m]=mlc_paper(names{j},X,Y,T);
    assert(isequal(size(H),size(Z)) && all(H(:)==0 | H(:)==1));
    assert(isequal(H,info.predictions{j}(:,info.fold==1)));
    assert(isequal(H(:,2:4),mlc_paper(m,T(2:4,:))));
    assert(isequal(size(mlc_paper(m,T([],:))),[size(Y,1),0]));
    assert(isequal(seed,rng) && strcmp(before,path));
end
% Both polytree implementations consume N-by-L natively.
addpath(fullfile(root,'papers','PACC'));
raw=PACC_train(X,Y');
assert(isequal(PACC_predict(raw,T)',info.predictions{1}(:,info.fold==1)));
assert(isequal(mlc_paper('PACC',X,Y,T,struct('mode','paper')),info.predictions{1}(:,info.fold==1)));
addpath(fullfile(root,'papers','PACCLDF'));
raw=PACCLDF_train(X,Y');
assert(isequal(PACCLDF_predict(raw,T)',info.predictions{2}(:,info.fold==1)));
% Ensure an invalid label matrix never leaves method paths behind.
before=path; failed=false;
try
    mlc_paper('MLSF',X,Y',T);
catch
    failed=true;
end
assert(failed && strcmp(before,path));
fprintf('PASS six paper methods, held-out predictions, paths and model reuse.\n');
end

function reset_session(saved,state)
path(saved); rng(state);
end
