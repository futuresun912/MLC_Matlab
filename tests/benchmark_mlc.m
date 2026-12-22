function benchmark_mlc(destination,names,methods)
%BENCHMARK_MLC Reproduce all full-size measurements or pass a cellstr subset.
%   addpath('tests'); benchmark_mlc('my_results.csv',{'flags','scene'})
%   Run from the project root. An existing destination is never overwritten.
%   Supply a cell array of method names as argument three, [] for all datasets
%   as argument two. Default method order reproduces the seven-method panel.
if nargin<2 || isempty(names)
    names={'flags','emotions','scene','yeast','CAL500','image','enron',...
           'medical','genbase','languagelog','corel5k','corel16k1','corel16k2',...
           'tmc2007','bibtex','mediamill','delicious'};
end
if isfile(destination), error('MLC:Exists','Choose a new destination.'); end
o=struct('seed',17,'maxRows',Inf,'verbose',false);
if nargin<3
    methods={'CC','CBMLC','CC_DR','CPLST','CLMLC','BR','KernelBR'};
end
if ischar(methods) || isstring(methods), methods=cellstr(methods); end
o.methods=methods;
file=fopen(destination,'w');
if file<0,error('MLC:File','Cannot open output file.');end
closeFile=onCleanup(@()fclose(file)); %#ok<NASGU>
fprintf(file,'dataset,fold,method,seconds,exact,hamming,macro,micro\n');
for i=1:numel(names)
    [~,~,result]=mlc_benchmark(names{i},o);
    for k=1:size(result,2)
        for j=1:numel(o.methods)
            fprintf(file,'%s,%d,%s,%.12g,%.17g,%.17g,%.17g,%.17g\n',...
                names{i},k,o.methods{j},result(:,k,j));
        end
    end
    fprintf('%s complete\n',names{i});
end
end
