function opts = clmlc_profile(k,variant)
%CLMLC_PROFILE Enhanced local model with the settings used for validation.
%   Use 20 clusters for smaller training sets and 100 for the large suite.
%   The benchmark driver chooses these using the published dataset groups.
%   clmlc_profile(k,'v13') enables stationary routing and sparse factors.
%   Omitting variant keeps the original V12 settings.
if nargin < 1, k = 20; end
if nargin < 2, variant = 'v12'; end
variant = validatestring(variant,{'v12','v13'});
validateattributes(k,{'numeric'},{'scalar','integer','positive','finite'});
opts = struct('k',double(k),'seed',1,'d',30,'n',5,'enhance',true, ...
    'v4',true,'v5',true,'v6',true,'v7',true,'v8',true, ...
    'v9',true,'v10',true,'v11',true,'v12',true);
if strcmp(variant,'v13'), opts.v13 = true; end
end
