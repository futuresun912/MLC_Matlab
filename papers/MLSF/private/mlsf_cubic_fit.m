function model = mlsf_cubic_fit(model,X,Y)
% Fit a cubic cosine kernel on each group's selected feature columns.
n = size(X,1);
for j=1:numel(model.groups)
    q = model.groups{j};
    if isempty(model.features{j}) || isfield(q,'hinge'), continue; end
    F = mlsf_unit_rows(X(:,model.features{j}));
    if isfield(model.options,'v7') && model.options.v7
        G = mlsf_gram_v7(F');
    elseif isfield(model.options,'v5') && model.options.v5
        G = mlsf_gram(F',true);
    else
        G = full(F*F');
    end
    G = G.*G.*G;
    G(1:n+1:end) = G(1:n+1:end)+.5;
    R = chol((G+G')/2);
    q.examples = F;
    q.dual = R\(R'\(Y(q.labels,:)'-q.prior));
    model.groups{j} = q;
end
end
