function model = PACCLDF_train(X,Y,opts)
%PACCLDF_TRAIN Fit a polytree classifier with label-dependent features.
%   model = PACCLDF_train(X,Y) uses sparse local scores and inner calibration.
%   Set mode='direct' for the same sparse logistic MAP without auxiliaries.
%   selector options for sparse and direct modes:
%     regularized (default)  joint screen and bounded backward elimination
%     backward               MI screen and bounded backward elimination
%     screen                 MI screen alone
%     forward                MI screen and forward search (V2)
%   dependency='adaptive' enables the new sparse decoder and region screen.
%   Set dependency='classic' to reproduce the earlier sparse policies.
%   maxFeatureFraction defaults to 0.20. At least one column is allowed.
%   model.sparsity reports per-label and model-wide direct support.
%   model = PACCLDF_train(X,Y,struct('mode','reference')) uses MAP alone.
% X has N observations by D attributes. Y has N rows and L binary columns.
if nargin < 3, opts = struct(); end
defaults = struct('mode','sparse','lambda',0.1,'maxParents',3, ...
    'featureFraction',[],'largeScale',[],'seed',17,'kernelLimit',5200, ...
    'maxFeatureFraction',0.20,'selector','regularized','dependency','adaptive');
if ~isstruct(opts) || ~isscalar(opts) || ~all(ismember(fieldnames(opts),fieldnames(defaults)))
    error('PACCLDF:Options','Use a scalar options struct with documented fields.');
end
keys = fieldnames(defaults);
for j=1:numel(keys)
    if ~isfield(opts,keys{j}), opts.(keys{j}) = defaults.(keys{j}); end
end
opts.dependency = validatestring(opts.dependency,{'adaptive','classic'});
opts.selector = validatestring(opts.selector,{'regularized','backward','forward','screen'});
opts.mode = validatestring(opts.mode,{'enhanced','reference','sparse','direct'});
validateattributes(opts.lambda,{'numeric'},{'real','scalar','positive','finite'});
validateattributes(opts.maxParents,{'numeric'},{'integer','scalar','>=',1,'<=',6});
validateattributes(opts.kernelLimit,{'numeric'},{'integer','scalar','positive','finite'});
validateattributes(opts.seed,{'numeric'},{'integer','scalar','nonnegative','<',2^48});
if ~isempty(opts.featureFraction)
    validateattributes(opts.featureFraction,{'numeric'},{'scalar','positive','<=',1});
end
if ~isempty(opts.largeScale)
    validateattributes(opts.largeScale,{'logical','numeric'},{'scalar','binary'});
end
validateattributes(X,{'numeric','logical'},{'real','nonempty','2d','finite'});
validateattributes(Y,{'numeric','logical'},{'real','nonempty','2d','binary','nrows',size(X,1)});
X = full(double(X));
Y = full(double(Y));
opts.seed = double(opts.seed);
opts.lambda = double(opts.lambda);
opts.maxParents = double(opts.maxParents);
opts.featureFraction = double(opts.featureFraction);
opts.kernelLimit = double(opts.kernelLimit);
n = size(X,1);
validateattributes(opts.maxFeatureFraction,{'numeric'},{'scalar','real','positive','<=',1});
opts.maxFeatureFraction = double(opts.maxFeatureFraction);
direct = strcmp(opts.mode,'direct');
enhanced = ~direct && ~strcmp(opts.mode,'reference');
cal = struct('weights',[1 0 0],'threshold',0.5,'exponent',0,'validationRows',0,'setBonus',0);
if enhanced && n >= 16
    % All transforms, feature selection and graph estimation are refit here.
    % The held-out data are never used as neighbours of themselves.
    order = pacc_order(n,opts.seed);
    k = max(1,round(n/4));
    v = order(1:k);
    t = order(k+1:end);
    if strcmp(opts.mode,'sparse')
        opts.design = pacc_local_design(X(t,:),Y(t,:),opts.kernelLimit,n);
    end
    inner = pacc_fit(X(t,:),Y(t,:),opts);
    % The optional joint MAP comparison is used only for small label sets.
    compareMap = strcmp(opts.mode,'sparse') && size(Y,2)<=log2(k);
    [map,channels] = pacc_channels(inner,X(v,:),compareMap);
    if strcmp(opts.mode,'sparse')
        cal = pacc_sparse_cal(channels,Y(v,:),inner);
        % If the holdout is larger than the binary state space, compare
        % with direct joint MAP. Prefer the smaller model when the benefit
        % is within a single standard error of the exact-match difference.
        if compareMap
            p = pacc_decode(channels,cal,inner);
            diff = all(p==Y(v,:),2)-all(map==Y(v,:),2);
            gain = PACCLDF_metrics(Y(v,:),p)-PACCLDF_metrics(Y(v,:),map);
            if (sum(gain)+gain(1))/5 <= std(diff)/sqrt(k)
                cal = struct('weights',[1 0 0],'threshold',.5,'exponent',0, ...
                    'validationRows',k,'setBonus',0,'one',false,'useMAP',true);
            end
        end
    else
        cal = pacc_calibrate(channels,Y(v,:),inner);
    end
    clear channels inner
elseif enhanced
    if strcmp(opts.mode,'sparse')
        opts.design = pacc_local_design(X,Y,opts.kernelLimit,n);
    end
    cal.weights = [.6 .4 0];
end
if direct
    opts.mode = 'sparse';
    cal.useMAP = true;
end
if isfield(cal,'useMAP') && cal.useMAP
    opts.mapOnly = true;
end
model = pacc_fit(X,Y,opts);
if direct, model.options.mode = 'direct'; end
if isfield(model.options,'design')
    model.design = model.options.design;
    model.options = rmfield(model.options,'design');
end
if isfield(model.options,'mapOnly')
    model.options = rmfield(model.options,'mapOnly');
end
model.calibration = cal;
% The full-feature legacy ensemble uses all columns regardless of which
% predictors enter its logistic stage. Report the complete cost.
if strcmp(opts.mode,'enhanced')
    active = repmat(size(X,2),1,size(Y,2));
    cols = 1:size(X,2);
else
    active = cellfun(@numel,model.features);
    cols = unique([model.features{:}]);
end
model.sparsity = struct('count',active,'meanFraction',mean(active)/size(X,2), ...
    'maxFraction',max(active)/size(X,2),'unionFraction',numel(cols)/size(X,2), ...
    'columns',cols);
end
