function S = mlsf_cubic_mix(model,X,S)
% Average the chain blend and the mask-specific kernel estimate.
for j=1:numel(model.groups)
    q = model.groups{j};
    if ~isfield(q,'dual'), continue; end
    F = mlsf_unit_rows(X(:,model.features{j}));
    if isfield(model.options,'v7') && model.options.v7 && issparse(F) && ...
            issparse(q.examples) && nnz(F)>=.07*numel(F) && ...
            numel(F)+numel(q.examples)<=2^21 && exist('OCTAVE_VERSION','builtin')
        H = full(F)*full(q.examples)';
    elseif isfield(model.options,'v5') && model.options.v5 && issparse(F) && ...
            issparse(q.examples) && nnz(F)>=.03*numel(F) && numel(F)<=2^20 && ...
            exist('OCTAVE_VERSION','builtin')
        H = full(F)*q.examples';
    else
        H = full(F*q.examples');
    end
    pred = (H.*H.*H)*q.dual+q.prior;
    S(q.labels,:) = (S(q.labels,:)+pred')/2;
end
end
