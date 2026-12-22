function [pred,model]=mlc_paper(name,X,Y,T,options)
%MLC_PAPER Train and apply a bundled implementation from a paper repository.
%   [H,m]=mlc_paper('MLSF',X,Y,T) takes N-by-D X and L-by-N binary Y.
%   H=mlc_paper(m,T2) predicts new rows without training a second time.
%   An optional fifth argument replaces the entire native options struct.
%   Supported names: PACC, PACCLDF, MLSF, CLMLC_V13, oCC, EoCC.
%   See papers/README.md for presets and citations. The wrapper restores
%   the calling path and random generator even if an estimator raises.
reuse=isstruct(name) && nargin==2;
if reuse
    model=name; T=X; name=model.method;
elseif nargin~=4 && nargin~=5
    error('MLC:Paper','Supply a fitted model and test rows, or a method, X, Y and T.');
end
names={'PACC','PACCLDF','MLSF','CLMLC_V13','oCC','EoCC'};
folders={'PACC','PACCLDF','MLSF','CLMLC','oCC','oCC'};
name=validatestring(name,names);
folder=folders{strcmp(name,names)};
source=fullfile(fileparts(mfilename('fullpath')),'papers',folder);
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
addpath(source,'-begin');
for step={'_train','_predict'}
    f=[folder step{1}];
    if ~strcmp(which(f),fullfile(source,[f '.m']))
        error('MLC:Path','Cannot resolve bundled %s. Run outside the standalone repository.',f);
    end
end
if ~reuse
    validateattributes(X,{'numeric','logical'},{'2d','real','finite','nonempty'});
    validateattributes(Y,{'numeric','logical'},{'2d','real','nonempty','binary','ncols',size(X,1)});
    if nargin<5
        switch name
            case 'CLMLC_V13'
                options=clmlc_profile(min(20,size(X,1)),'v13');
            case 'MLSF'
                options=struct('enhance',true,'v13',true,'maxFeatureFraction',.5);
            case {'oCC','EoCC'}
                options=occ_profile(X,'v13');
            otherwise
                options=struct();
        end
    end
    switch name
        case 'PACC'
            native=PACC_train(X,Y',options);
        case 'PACCLDF'
            native=PACCLDF_train(X,Y',options);
        case 'MLSF'
            native=MLSF_train(X,Y,options);
        case 'CLMLC_V13'
            native=CLMLC_train(X,Y,options);
        case {'oCC','EoCC'}
            native=oCC_train(X,Y,options,strcmp(name,'EoCC'));
    end
    model=struct('method',name,'native',native,'width',size(X,2),'labels',size(Y,1));
end
validateattributes(T,{'numeric','logical'},{'2d','real','finite','ncols',model.width});
if size(T,1)==0
    pred=zeros(model.labels,0);
    return
end
switch name
    case 'PACC'
        pred=PACC_predict(model.native,T)';
    case 'PACCLDF'
        pred=PACCLDF_predict(model.native,T)';
    case 'MLSF'
        pred=MLSF_predict(model.native,T);
    case 'CLMLC_V13'
        pred=CLMLC_predict(model.native,T);
    case {'oCC','EoCC'}
        pred=oCC_predict(model.native,T);
end
pred=double(pred);
end

function reset_session(saved,state)
path(saved); rng(state);
end
