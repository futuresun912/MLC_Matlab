function model = MLSF_pack(model)
%MLSF_PACK Cache transposed ridge maps for repeated sparse binary inference.
%   packed = MLSF_pack(model);
%   [pred,scores] = MLSF_predict(packed,Xtest);
%   Requires a V8 or later model with a nonempty binary ridge fit in every group.
%   Hinge, kernel and empty-feature groups are unsupported. Dense or
%   nonbinary test blocks still use the standard scorer. The cache adds
%   one copy of the weights and a group-by-feature membership matrix.
%   A V11 model with evidence also packs its masked projection when the
%   cache fits in 32 MiB. Repack after changing coefficients or masks.
if ~isstruct(model) || ~isscalar(model) || ~isfield(model,'options') || ...
        ~isfield(model.options,'v8') || ~model.options.v8 || ...
        ~isfield(model,'groups') || isempty(model.groups)
    error('MLSF:Pack','Expected an MLSF_train model with V8 or later enabled.');
end
model.nonempty = full(model.nonempty);
groups = numel(model.groups);
for j=1:groups
    q = model.groups{j};
    if ~isfield(q,'intercept') || ~q.binary || q.energy<=0
        error('MLSF:Pack','Group %d requires a nonempty binary ridge fit.',j);
    end
end
% Use a dense mask for fast dense-by-sparse products on modest problems.
% Keep large masks sparse to bound additional dense storage at 32 MiB.
if groups*model.dimension<=2^22
    p.mask = zeros(groups,model.dimension);
else
    p.mask = spalloc(groups,model.dimension,sum(cellfun(@numel,model.features)));
end
p.energy = zeros(groups,1);
p.weights = cell(groups,1);
cacheEvidence = isfield(model,'evidence') && numel(model.prior)*model.dimension<=2^22;
if cacheEvidence
    p.evidence = zeros(numel(model.prior),model.dimension);
end
for j=1:groups
    q = model.groups{j};
    p.mask(j,model.features{j}) = 1;
    p.energy(j) = q.energy;
    p.weights{j} = q.weights';
    if cacheEvidence
        p.evidence(q.labels,model.features{j}) = model.evidence.coef{j}';
    end
end
model.packed = p;
end
