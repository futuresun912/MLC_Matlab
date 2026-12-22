function S = mlsf_blend_v6(m,X,S)
% The unnormalized and normalized heads use the same group-specific columns.
for j=1:numel(m.groups)
    q=m.groups{j};
    if ~isfield(q,'directV6'), continue; end
    scores=double(X(:,m.features{j}))*q.directV6;
    S(q.labels,:) = .5*(S(q.labels,:)+scores');
end
end
