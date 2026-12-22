function o=pacc_options(user,d,L)
o=struct('mode','paper','structure','auto','lambda',1,'maxParents',3, ...
    'holdout',.25,'seed',17,'alpha',.05,'steps',600,'tolerance',1e-5, ...
    'structureSteps',400,'structureTolerance',1e-3,'categorical',[], ...
    'batchSize',1024,'landmarks',1024);
if ~isstruct(user) || ~isscalar(user), error('PACC:Options','Expected a scalar struct.'); end
keys=fieldnames(user);
for i=1:numel(keys)
    k=keys{i};
    if ~isfield(o,k), error('PACC:Options','Unknown option %s.',k); end
    o.(k)=user.(k);
end
o.mode=validatestring(o.mode,{'paper','enhanced'});
o.structure=validatestring(o.structure,{'auto','conditional','marginal'});
if strcmp(o.structure,'auto')
    if L<=45, o.structure='conditional'; else, o.structure='marginal'; end
end
for key={'lambda','tolerance','structureTolerance'}
    validateattributes(o.(key{1}),{'numeric'},{'scalar','positive','real','finite'});
end
for key={'steps','structureSteps','batchSize','landmarks'}
    validateattributes(o.(key{1}),{'numeric'},{'scalar','positive','real','integer','finite'});
end
validateattributes(o.maxParents,{'numeric'},{'scalar','positive','integer','real','<=',10});
validateattributes(o.seed,{'numeric'},{'scalar','integer','real','>=',0,'<',2^32});
validateattributes(o.alpha,{'numeric'},{'scalar','real','>',0,'<=',1});
validateattributes(o.holdout,{'numeric'},{'scalar','real','>',0,'<=',.5});
if ~isnumeric(o.categorical), error('PACC:Options','Use numeric column indices.'); end
if ~isempty(o.categorical)
    validateattributes(o.categorical,{'numeric'},{'real','vector','integer','>=',1,'<=',d});
end
% Normalize integer-valued options before matrix arithmetic.
fields=fieldnames(o);
for i=1:numel(fields)
    key=fields{i};
    if isnumeric(o.(key)), o.(key)=double(o.(key)); end
end
end
