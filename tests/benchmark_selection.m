function [results,pred,columns,selectionSeconds]=benchmark_selection(fsdrRoot)
%BENCHMARK_SELECTION Enron bridge between ML-FSDR and MLC_Matlab.
%   Only this cross-project example needs a checkout of ML-FSDR.
%   The two bundled copies of Enron must agree in features, labels and order.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1, fsdrRoot=fullfile(fileparts(root),'ML-FSDR'); end
saved=path;
restore=onCleanup(@()path(saved)); %#ok<NASGU>
addpath(root,fsdrRoot);
d=load(fullfile(root,'data','enron.mat'),'data','target');
f=load(fullfile(fsdrRoot,'data','enron.mat'),'data','target');
assert(isequal(d.data,f.data) && isequal(d.target,f.target));
ids=dlmread(fullfile(fsdrRoot,'tests','enron_folds.csv'),',');
o=struct('foldId',ids,'seed',17,'methods',{{'BR','CC','KernelBR'}},...
    'verbose',false,'storePredictions',true,'featureCount',50);
names={'reader','reader_stable','mlsf'};
pred=false(size(d.target,1),size(d.target,2),3,3);
results=zeros(5,5,3,3); columns=zeros(o.featureCount,5,3); selectionSeconds=zeros(5,3);
for j=1:numel(names)
    o.selector=@(A,B)FSDR_select(A,B,names{j});
    [~,~,results(:,:,:,j),info]=mlc_benchmark(d,o);
    columns(:,:,j)=cat(2,info.columns{:});
    selectionSeconds(:,j)=info.selectionSeconds(:);
    pred(:,:,:,j)=cat(3,info.predictions{:});
    fprintf('%s  selection %.3fs  BR, CC and KernelBR complete\n',names{j},sum(selectionSeconds(:,j)));
end
end
