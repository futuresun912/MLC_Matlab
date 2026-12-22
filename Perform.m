% Run the original five-method experiment. No toolbox or path setup needed.
dataset='scene';
num_cluster=5; ratio=.8; max_num=6000; num_fold=5;
opts=struct('folds',num_fold,'clusters',num_cluster,'ratio',ratio,'maxRows',max_num,'seed',1);
[meanResults,stdResults,Results,info]=mlc_benchmark(dataset,opts);
% Keep historical results intact. Save new runs to a separate directory.
runDir=fullfile(fileparts(mfilename('fullpath')),'runs');
if ~isfolder(runDir), mkdir(runDir); end
filename=fullfile(runDir,[dataset '.mat']);
save(filename,'meanResults','stdResults','Results','info','-v7');
