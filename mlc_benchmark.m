function [meanResults,stdResults,Results,info] = mlc_benchmark(dataset,opts)
%MLC_BENCHMARK Compare classifiers on common splits, defaulting to the original five.
%   [mu,se,folds,details]=mlc_benchmark('scene',struct('seed',17));
%   Rows: runtime in seconds, exact match, Hamming score, macro and micro F1.
%   folds has size 5 x K x M. mu and se have size 5 x M.
%   A dataset can also be an explicit MAT path or a struct with fields
%   data/target or train_data/train_target/test_data/test_target.
%   opts.maxRows defaults to 6000 as in Perform. Inf uses every example.
%   opts.storePredictions adds an L-by-N logical matrix per method to info.
if nargin<1, dataset='scene'; end
if nargin<2, opts=struct(); end
o=options(opts);
root=fileparts(mfilename('fullpath'));
oldpath=path; oldrng=rng;
restore=onCleanup(@()reset_session(oldpath,oldrng)); %#ok<NASGU>
addpath(fullfile(root,'evaluation'),genpath(fullfile(root,'method')));
rng(o.seed,'twister');
[X,Y,fold,rows,heldout]=read_input(dataset,root,o);
K=max(fold); M=numel(o.methods);
Results=zeros(5,K,M);
info=struct('methods',{o.methods},'metrics',{{'Seconds','ExactMatch','HammingScore','MacroF1','MicroF1'}},...
    'fold',fold,'rows',rows,'heldout',heldout,'options',o,'seeds',zeros(K,M));
info.options=rmfield(o,'id');
if o.storePredictions
    info.predictions=cell(1,M);
    for j=1:M, info.predictions{j}=false(size(Y)); end
end
for k=1:K
    test=(fold==k); train=~test;
    A=X(train,:); B=Y(:,train); T=X(test,:); Z=Y(:,test);
    if o.verbose, fprintf('Fold %d/%d  train %d  test %d\n',k,K,size(A,1),size(T,1)); end
    for j=1:M
        % Independent streams keep scores invariant to method ordering.
        seed=mod(o.seed+1009*k+17*o.id(j),2^32);
        rng(seed,'twister'); info.seeds(k,j)=seed;
        t=tic;
        switch o.methods{j}
            case 'CC',       P=CCridge(A,B,T);
            case 'CBMLC',    P=CBMLC(A,B,T,o.clusters,@CCridge);
            case 'CC_DR',    P=CC_DR(A,B,T,'OPLS');
            case 'CPLST',    P=CPLST(A,B,T,o.ratio);
            case 'CLMLC',    P=CLMLC(A,B,T,o.clusters,@metaCC);
            case 'BR',       P=BRridge(A,B,T);
            case 'KernelBR', P=KernelBR(A,B,T);
            case 'ShrinkCLMLC', P=ShrinkCLMLC(A,B,T,o.clusters);
            otherwise
                P=mlc_paper(o.methods{j},A,B,T);
        end
        elapsed=toc(t);
        if ~isequal(size(P),size(Z)) || any(P(:)~=0 & P(:)~=1)
            error('MLC:Predictions','Invalid predictions from %s.',o.methods{j});
        end
        [e,h,f,u]=Evaluation(P,Z);
        Results(:,k,j)=[elapsed;e;h;f;u];
        if o.storePredictions, info.predictions{j}(:,test)=P; end
    end
end
meanResults=reshape(mean(Results,2),5,M);
stdResults=reshape(std(Results,0,2),5,M)/sqrt(K);
if heldout, stdResults(:)=NaN; end % one test set has no fold uncertainty
if o.verbose
    fprintf('Method         Seconds    Exact  Hamming  MacroF1  MicroF1\n');
    for j=1:M, fprintf('%-12s %9.4f %8.5f %8.5f %8.5f %8.5f\n',o.methods{j},meanResults(:,j)); end
end
end

function o=options(user)
if ~isstruct(user)||~isscalar(user), error('MLC:Options','Options must be a scalar struct.'); end
names={'CC','CBMLC','CC_DR','CPLST','CLMLC','BR','KernelBR','ShrinkCLMLC',...
       'PACC','PACCLDF','MLSF','CLMLC_V13','oCC','EoCC'};
o=struct('folds',5,'seed',1,'clusters',5,'ratio',.8,'maxRows',6000, ...
    'verbose',true,'storePredictions',false,'methods',{names(1:5)});
for key=fieldnames(user)'
    f=key{1};
    if ~isfield(o,f), error('MLC:Options','Unknown option %s.',f); end
    o.(f)=user.(f);
end
for key={'folds','seed','clusters'}
    f=key{1};validateattributes(o.(f),{'numeric'},{'real','scalar','finite','integer','nonnegative'});
    o.(f)=double(o.(f));
end
if o.folds<2 || o.clusters<1 || o.seed>=2^32, error('MLC:Options','Invalid folds, clusters or seed.'); end
validateattributes(o.ratio,{'numeric'},{'real','scalar','positive','<=',1});
validateattributes(o.maxRows,{'numeric'},{'real','scalar','positive'});
o.ratio=double(o.ratio); o.maxRows=double(o.maxRows);
if o.maxRows~=floor(o.maxRows), error('MLC:Options','Expected integral maxRows or Inf.'); end
for key={'verbose','storePredictions'}
    validateattributes(o.(key{1}),{'numeric','logical'},{'binary','scalar'});
end
if ischar(o.methods)||isstring(o.methods), o.methods=cellstr(o.methods); end
if ~iscellstr(o.methods)||isempty(o.methods)||~isvector(o.methods) %#ok<ISCLSTR>
    error('MLC:Options','Specify one or more method names.');
end
o.methods=o.methods(:)';
[ok,id]=ismember(o.methods,names);
if ~all(ok)||numel(unique(id))~=numel(id),error('MLC:Options','Unknown or repeated method.');end
o.id=id;
end

function [X,Y,fold,rows,heldout]=read_input(dataset,root,o)
if isstruct(dataset) && isscalar(dataset)
    d=dataset;
else
    filename=char(dataset);
    [folder,~,ext]=fileparts(filename);
    if isempty(ext), filename=[filename '.mat']; end
    if isempty(folder), filename=fullfile(root,'data',filename); end
    d=load(filename);
end
heldout=all(isfield(d,{'train_data','train_target','test_data','test_target'}));
if heldout
    [A,B]=validate_split(d.train_data,d.train_target);
    [T,Z]=validate_split(d.test_data,d.test_target);
    if size(A,2)~=size(T,2) || size(B,1)~=size(Z,1)
        error('MLC:Size','Incompatible training and held-out matrices.');
    end
    X=[A;T]; Y=[B Z]; rows=1:size(X,1);
    fold=[zeros(1,size(A,1)) ones(1,size(T,1))];
elseif all(isfield(d,{'data','target'}))
    [X,Y]=validate_split(d.data,d.target);
    n=size(X,1); rows=1:n;
    if n>o.maxRows
        rows=randperm(n,o.maxRows); X=X(rows,:); Y=Y(:,rows); n=o.maxRows;
    end
    if n<o.folds, error('MLC:Folds','Fewer rows than folds.'); end
    fold=zeros(1,n); fold(randperm(n))=mod(0:n-1,o.folds)+1;
else
    error('MLC:Input','Expected data and target or a fixed train/test split.');
end
end

function [X,Y]=validate_split(X,Y)
validateattributes(X,{'numeric','logical'},{'2d','real','finite','nonempty'});
X=double(X);Y=double(mlc_binary(Y));
if size(X,1)~=size(Y,2),error('MLC:Size','Expected one target column per sample.');end
end

function reset_session(oldpath,oldrng)
path(oldpath); rng(oldrng);
end
