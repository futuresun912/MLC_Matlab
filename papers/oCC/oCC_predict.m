function [pred,scores,rankScore] = oCC_predict(model,X,batchSize,format)
%OCC_PREDICT Return binary decisions and signed margins or vote fractions.
%   Only predictions of previously visited labels enter each node.
%   P = oCC_predict(model,X,512,'sparse') keeps sparse decisions.
%   [P,S,R] = oCC_predict(model,X) returns full matrices S and R.
%   For enhanced models, S is the signed decision margin. R contains
%   the aggregate response before label offsets, template decisions
%   and nonempty-set enforcement, for ranking metrics such as One-Error.
%   Classic models return their usual score or vote fraction in both.
if nargin<4, format = 'dense'; end
format = validatestring(format,{'dense','sparse'});
validateattributes(X,{'numeric','logical'},{'real','2d','ncols',model.dimension});
if issparse(X)
    validateattributes(nonzeros(X),{'numeric','logical'},{'finite'});
else
    validateattributes(X,{'numeric','logical'},{'finite'});
end
%   When enhance=true, the second output is a signed margin and the
%   boundary is zero for both single chains and ensembles.
if nargin<3 || isempty(batchSize), batchSize = 2048; end
validateattributes(batchSize,{'numeric'},{'real','scalar','positive','integer','finite'});
batchSize = double(batchSize);
if strcmp(format,'sparse')
    n = size(X,1);
    L = model.labels;
    pred = sparse(L,0);
    if nargout>1, scores = zeros(L,n); end
    if nargout>2, rankScore = zeros(L,n); end
    if n==0, return; end
    parts = cell(1,ceil(n/batchSize));
    for first=1:batchSize:n
        rows = first:min(n,first+batchSize-1);
        if nargout>2
            [block,values,rank] = oCC_predict(model,X(rows,:),batchSize);
            rankScore(:,rows) = rank;
            scores(:,rows) = values;
        elseif nargout>1
            [block,values] = oCC_predict(model,X(rows,:),batchSize);
            scores(:,rows) = values;
        else
            block = oCC_predict(model,X(rows,:),batchSize);
        end
        parts{1+(first-1)/batchSize} = sparse(block);
    end
    pred = [parts{:}];
    return
end
if isfield(model,'enhanced') && model.enhanced
    if nargout>2
        [pred,scores,rankScore] = occ_enhanced_predict(model,double(X),batchSize);
    elseif nargout>1
        [pred,scores] = occ_enhanced_predict(model,double(X),batchSize);
    else
        pred = occ_enhanced_predict(model,double(X),batchSize);
    end
    return
end
n = size(X,1);
L = model.labels;
pred = zeros(L,n);
if nargout>1, scores = pred; end
calibrated = isfield(model,'calibration') && ~isempty(model.calibration);
for first=1:batchSize:n
    rows = first:min(n,first+batchSize-1);
    total = zeros(L,numel(rows));
    if calibrated, raw = zeros(size(total)); end
    for i=1:numel(model.chains)
        q = model.chains{i};
        Z = double(X(rows,q.columns));
        if ~isempty(q.center), Z = (full(Z)-q.center)./q.scale; end
        P = zeros(size(total));
        packed = isfield(q,'direct');
        if packed, direct = full(Z*q.direct); end
        for j=q.order
            a = q.parents{j};
            if packed
                z = q.bias(j)+direct(:,j)';
            else
                f = q.features{j};
                z = q.bias(j)+full(Z(:,f)*q.weights{j})';
            end
            if ~isempty(a), z=z+q.effects{j}'*P(a,:); end
            P(j,:) = z>=0;
            if calibrated, raw(j,:)=z; end
            if ~model.ensemble && nargout>1, scores(j,rows)=z; end
        end
        total = total+P;
    end
    if calibrated
        adjusted = occ_decode(raw,model.calibration);
        pred(:,rows) = adjusted>=0;
        if nargout>1, scores(:,rows)=adjusted; end
        continue
    end
    if model.ensemble
        total = total/numel(model.chains);
        if nargout>1, scores(:,rows)=total; end
    end
    pred(:,rows) = total>=.5;
end
if nargout>2, rankScore = scores; end
end
