function times = benchmark_reuse()
%BENCHMARK_REUSE Four disjoint query batches on one fixed training split.
%   Columns are seconds for four full calls, fit once, and four predictions.
%   Each row compares calls to the same version with both outputs requested.
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
addpath(fullfile(root,'method','ProTrans'));
names={'flags','emotions','scene','CAL500','enron','image','yeast'};
times=zeros(numel(names),3);
for i=1:numel(names)
    d=load(fullfile(root,'data',[names{i} '.mat']));
    if strcmp(names{i},'image')
        X=d.train_data; Y=d.train_target; T=d.test_data;
    else
        rng(17,'twister'); n=size(d.data,1);
        fold=zeros(1,n); fold(randperm(n))=mod(0:n-1,5)+1;
        X=d.data(fold~=1,:); Y=d.target(:,fold~=1); T=d.data(fold==1,:);
    end
    X=double(X); Y=double(Y>0); T=double(T);
    if i==1, KernelBR(X,Y,T); end
    edges=round(linspace(0,size(T,1),5));
    decisions=cell(2,4); scores=cell(2,4);
    for mode=circshift([1 2],[0 mod(i-1,2)])
        if mode==2
            timer=tic;
            model=KernelBR_fit(X,Y);
            times(i,2)=toc(timer);
        end
        timer=tic;
        for j=1:4
            q=edges(j)+1:edges(j+1);
            if mode==1
                [decisions{1,j},scores{1,j}]=KernelBR(X,Y,T(q,:));
            else
                [decisions{2,j},scores{2,j}]=KernelBR_predict(model,T(q,:));
            end
        end
        times(i,2*mode-1)=toc(timer);
    end
    assert(isequal(decisions(1,:),decisions(2,:)));
    for j=1:4
        assert(norm(scores{1,j}-scores{2,j},'fro')<1e-9);
    end
    fprintf('%s  refit %.4fs  reuse %.4fs\n',names{i},times(i,1),sum(times(i,2:3)));
end
end

function reset_session(saved,state)
path(saved); rng(state);
end
