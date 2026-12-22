function [scores,route,extra] = cl_channels(model,X,weights)
%CL_CHANNELS Each test row uses the nearest cluster only.
%   For calibration expose all local scores. At deployment return the
%   fitted weighted average and skip unused ridge models.
Z = X*model.projection-model.center*model.projection;
route = cl_nearest(Z,model.centres);
scores = zeros(model.labels,size(X,1));
allScores = nargout>2;
if allScores, extra = {scores,scores}; end
for k=unique(route)'
    id = route==k;
    q = model.local{k};
    if isempty(q.active), continue; end
    [~,s] = cl_apply(q,Z(id,:));
    value = weights(1)*s;
    if allScores || weights(2)>0
        z = apply_ridge(q.projected,Z(id,:));
        if allScores, extra{1}(q.active,id) = z; end
        value = value+weights(2)*z;
    end
    if allScores || weights(3)>0
        raw = X(id,:);
        raw = cl_normalize(raw);
        u = apply_ridge(q.original,raw);
        if allScores, extra{2}(q.active,id) = u; end
        value = value+weights(3)*u;
    end
    scores(q.active,id) = value;
end
end

function S = apply_ridge(a,X)
X = [ones(size(X,1),1),X];
if isfield(a,'basis'), X = X*a.basis'; end
S = (X*a.weights)';
end
