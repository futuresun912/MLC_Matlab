function [map,channels,nonempty] = pacc_channels(m,X,needMap,selectedOnly)
% Calibration and diagnostics can request every channel. Normal prediction
% omits unused experts and skips joint traceback if only scores are needed.
if nargin<3, needMap = true; end
if nargin<4, selectedOnly = false; end
region = selectedOnly && isfield(m.calibration,'region') && m.calibration.region;
if needMap || ~region || nargout>2
    [base,coef] = pacc_logits(m.node,X);
end
if nargout>2
    [map,post,nonempty] = pacc_infer(m.parents,base,coef);
elseif region
    map = [];
    if needMap, map = pacc_infer(m.parents,base,coef); end
    post = [];
else
    [map,post] = pacc_infer(m.parents,base,coef,needMap);
end
channels = {post};
if strcmp(m.options.mode,'reference') || ~isfield(m,'sets'), return; end
if selectedOnly && ~region && all(m.calibration.weights(2:3)==0)
    channels{2} = 0;
    channels{3} = 0;
    return
end
if strcmp(m.options.mode,'sparse')
    if ~region
        [channels{2},channels{3}] = pacc_sparse_scores(m.local,X,m.features);
    end
    if isfield(m.local,'prototype')
        if isfield(m,'region')
            [channels{3},s] = pacc_prototype_scores(m.local.prototype,X,true);
            if ~selectedOnly || region
                [z,w] = pacc_logits(m.region.node,asinh(s));
                [~,channels{4}] = pacc_singleton(m.region.parents,z,w);
            end
        else
            channels{3} = pacc_prototype_scores(m.local.prototype,X);
        end
    end
    return
end
k = m.kernel;
Z = pacc_transform(k,X);
n = size(k.Z,1);
kn = min(n,32);
ridge = zeros(size(post));
local = ridge;
for start=1:256:size(X,1)
    rows = start:min(start+255,size(X,1));
    [G,S] = pacc_kernel(k,Z(rows,:),k.Z);
    if k.primal
        ridge(rows,:) = [Z(rows,:),ones(numel(rows),1)]*k.alpha;
    else
        ridge(rows,:) = G(:,k.centres)*k.alpha;
    end
    % In enhanced mode a different BLAS block size can reorder tied
    % neighbours at the cutoff. Rank to 12 decimals, breaking ties by
    % training order. Keep the original similarities for the weights.
    [~,idx] = sort(round(S*1e12),2,'descend');
    idx = idx(:,1:kn);
    val = S((1:numel(rows))' + (idx-1)*numel(rows));
    val = reshape(val,numel(rows),kn);
    w = exp(12*(val-val(:,1)));
    w = w ./ sum(w,2);
    W = sparse(repmat((1:numel(rows))',kn,1),idx(:),w(:),numel(rows),n);
    local(rows,:) = full(W*k.Y);
end
channels{2} = min(1,max(0,ridge));
channels{3} = local;
end
