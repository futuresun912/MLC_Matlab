function [pred,scores,reference,nonempty] = PACCLDF_predict(model,X,batchSize)
%PACCLDF_PREDICT Predict labels, scores, joint MAP and nonempty MAP.
%   pred = PACCLDF_predict(model,X) evaluates only the chosen rule.
%   [pred,scores,map,nonempty] = PACCLDF_predict(model,X,512) limits
%   temporary calculations to 512 rows. Omit batchSize for one batch.
% Scores precede any set correction. In MAP-only models they are fitted
% marginals. Thresholding them at 0.5 need not recover the decisions.
validateattributes(X,{'numeric','logical'},{'2d','nonempty','real','finite','ncols',model.dimension});
n = size(X,1);
if nargin<3 || isempty(batchSize)
    batchSize = n;
else
    validateattributes(batchSize,{'numeric'},{'scalar','real','integer','positive','finite'});
    batchSize = min(n,double(batchSize));
end
k = max(1,nargout);
if batchSize==n
    [pred,scores,reference,nonempty] = predict_block(model,X,k);
    return
end
% Retain the model's output types and preallocate only requested matrices.
L = numel(model.parents);
if isfield(model,'sets'), pred = false(n,L); else, pred = zeros(n,L); end
if k>=2, scores = zeros(n,L); end
if k>=3, reference = zeros(n,L); end
if k>=4, nonempty = zeros(n,L); end
for start=1:batchSize:n
    rows = start:min(n,start+batchSize-1);
    [p,s,r,q] = predict_block(model,X(rows,:),k);
    pred(rows,:) = p;
    if k>=2, scores(rows,:) = s; end
    if k>=3, reference(rows,:) = r; end
    if k>=4, nonempty(rows,:) = q; end
end
end

function [pred,scores,reference,nonempty] = predict_block(model,X,k)
X = double(X);
if isfield(model,'kernel') || (isfield(model,'local') && ~model.local.linear)
    X = full(X);
end
scores = [];
reference = [];
nonempty = [];
direct = ~isfield(model,'sets');
if k==1 && direct
    [base,coef] = pacc_logits(model.node,X);
    pred = pacc_infer(model.parents,base,coef);
    return
end
if k==4
    [reference,channels,nonempty] = pacc_channels(model,X,true,true);
else
    [reference,channels] = pacc_channels(model,X,direct || k>=3,true);
end
if direct
    pred = reference;
    scores = channels{1};
else
    [pred,scores] = pacc_decode(channels,model.calibration,model);
end
end
